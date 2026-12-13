"""Fit and merge attention LoRA plus the WeVisOne visual projectors offline on GB10."""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from augment_wevis import pseudocolor, training_sample, training_order
from compare_vlm import PROMPT, write_json
from vision_pilot import load_views


class LoRALinear(nn.Module):
    def __init__(self, base, rank):
        super().__init__()
        self.base = base
        self.scale = 2.0
        self.down = nn.Linear(base.in_features, rank, bias=False, device=base.weight.device)
        self.up = nn.Linear(rank, base.out_features, bias=False, device=base.weight.device)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)

    def forward(self, inputs):
        return self.base(inputs) + self.up(self.down(inputs.float())).to(inputs.dtype) * self.scale

    @torch.no_grad()
    def merge(self):
        self.base.weight.copy_(self.base.weight.float() + self.scale * (self.up.weight @ self.down.weight))
        return self.base


def attach(model, rank, mlp=False):
    model.requires_grad_(False)
    vision = model.model.visual
    vision.merger.requires_grad_(True)
    vision.deepstack_merger_list.requires_grad_(True)
    patches = []
    for block in model.model.language_model.layers:
        targets = [(block.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj"))]
        if mlp:
            targets.append((block.mlp, ("gate_proj", "up_proj", "down_proj")))
        for parent, names in targets:
            for name in names:
                layer = LoRALinear(getattr(parent, name), rank)
                setattr(parent, name, layer)
                patches.append((parent, name, layer))
    return patches


def prepare(processor, row, edge, transformed=None, color=False, sensor_edge=None):
    if transformed is None and row.get("packed"):
        from packed_cp16b import packed_views
        transformed = packed_views(row["images"], edge, sensor_edge), row["answer"]
    views, answer_text = transformed if transformed is not None else (load_views(row["images"], edge, sensor_edge), row["answer"])
    if color:
        views = pseudocolor(views)
    content = [{"type": "image"} for _ in views] + [{"type": "text", "text": row.get("prompt", PROMPT)}]
    prefix = processor.apply_chat_template([{"role":"user","content":content}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)
    batch = processor(text=[prefix], images=views, return_tensors="pt")
    if row.get("trace_grid"):
        grid = batch["image_grid_thw"].tolist()
        print("image_grid_thw", row["name"], grid, flush=True)
        write_json(row["trace_grid"], grid)
    answer = processor.tokenizer(answer_text + "<|im_end|>", add_special_tokens=False,
                                 return_tensors="pt").input_ids
    batch["input_ids"] = torch.cat([batch["input_ids"], answer], dim=1)
    batch["attention_mask"] = torch.ones_like(batch["input_ids"])
    if "mm_token_type_ids" in batch:
        batch["mm_token_type_ids"] = torch.cat([batch["mm_token_type_ids"], torch.zeros_like(answer)], dim=1)
    return batch.to("cuda"), answer.to("cuda")


def loss_on(model, processor, row, edge, transformed=None, color=False, sensor_edge=None, coord_loss_weight=False):
    batch, answer = prepare(processor, row, edge, transformed, color, sensor_edge)
    logits = model(**batch, use_cache=False, logits_to_keep=answer.size(1)+1).logits[:, :-1]
    if coord_loss_weight:
        from cp21b import token_weights
        text = (transformed[1] if transformed else row["answer"]) + "<|im_end|>"
        encoded = processor.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        if encoded.input_ids != answer.flatten().tolist():
            raise ValueError("Answer tokenization changed")
        weights = token_weights(text, encoded.offset_mapping)
        losses = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), answer.flatten(), reduction="none")
        w = losses.new_tensor(weights)
        return (losses * w).sum() / w.sum()
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), answer.flatten())


def run(args):
    if not (0 <= args.tile_prob <= 1 and 0 <= args.tile_overlap < 1 and 0 <= args.tile_min_vis <= 1):
        raise ValueError("Invalid tile probability, overlap or visible fraction")
    if args.bidirectional_order and (args.dynamic_query or args.packed):
        raise ValueError("Full-class ordering requires unpacked, fixed queries")
    torch.manual_seed(42)
    processor = AutoProcessor.from_pretrained(args.base, local_files_only=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(args.base, local_files_only=True,
                    dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda")
    patches = [] if args.scope == 'full' else attach(model, args.rank, args.mlp)
    train = json.loads((args.data/"train.json").read_text())
    val = json.loads((args.data/"val.json").read_text())
    if args.packed:
        from packed_cp16b import packed_prompt, packed_sample
        if args.augment != ["flip"] or args.tile_prob or args.dynamic_query or args.pseudocolor:
            raise ValueError("Packed inputs require flip alone")
        for row in train + val:
            row.update(packed=True, prompt=packed_prompt(PROMPT))
            if args.smoke:
                row["trace_grid"] = args.output / "grids" / (row["name"] + ".json")
    train_names, val_names = ({row["name"] for row in rows} for rows in (train, val))
    if args.all_train:
        official = {p.name for p in Path("data/Train2000/visible").iterdir() if p.is_file() and p.suffix.lower() in (".png",".jpeg",".jpg")}
        if len(train)!=2000 or train_names!=official or val or len(official)!=2000:
            raise ValueError("Expected exactly the official Train2000 and an empty validation set")
    elif len(train_names)!=len(train) or len(val_names)!=400 or train_names & val_names:
        raise ValueError("Invalid held-out split")
    groups = []
    if args.scope == "full":
        model.float().requires_grad_(True)
        groups.append(dict(params=list(model.parameters()), lr=args.lr/10))
    else:
        adapters = [p for _, _, layer in patches for m in (layer.down, layer.up) for p in m.parameters()]
        vision = model.model.visual
        projectors = [vision.merger, vision.deepstack_merger_list]
        for projector in projectors:
            projector.float()
        projector_params = [p for m in projectors for p in m.parameters()]
        groups = [dict(params=adapters, lr=args.lr), dict(params=projector_params, lr=args.lr/5)]
        if args.scope == "vision":
            frozen = [p for p in vision.parameters() if not p.requires_grad]
            vision.float().requires_grad_(True)
            groups.append(dict(params=frozen, lr=args.lr/50))
    optimized = [p for group in groups for p in group["params"]]
    optimizer = torch.optim.AdamW(groups, foreach=False)
    scheduler = None
    if args.cosine:
        steps = args.epochs * (1 if args.smoke else math.ceil(len(train)/args.accumulate))
        warmup = max(1, round(steps * .05))
        def lr_factor(step):
            if step < warmup:
                return (step+1)/warmup
            progress = min(1., (step-warmup)/max(1, steps-warmup-1))
            return (1 + math.cos(math.pi*progress)) / 2
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    suspect = set()
    if args.audit:
        audit = json.loads(args.audit.read_text())
        if set(audit) != train_names:
            raise ValueError("Audit must cover the exact training split")
        suspect = {n for n in audit if audit[n]["high_suspicion"]}
    if args.noise_policy != "all" and not args.audit:
        raise ValueError("Noise policy requires a training-only audit")
    clean = [row for row in train if row["name"] not in suspect]
    model.train()
    start = time.monotonic()
    logs = []
    resume = getattr(args, "resume_epochs", False)
    args.output.mkdir(exist_ok=resume, parents=True)
    metadata = {key:str(value) if isinstance(value, Path) else value for key,value in vars(args).items()}
    for key in ("coord_loss_weight", "bidirectional_order"):
        if not metadata[key]:
            del metadata[key]
    if resume and (args.output/"config.json").exists() and json.loads((args.output/"config.json").read_text()) != metadata:
        raise ValueError("Checkpoint recipe differs from the requested run")
    write_json(args.output/"config.json", metadata)
    checkpoint = args.output/"epoch.pt"
    first_epoch = 0
    if resume and checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        with torch.no_grad():
            for p, saved in zip(optimized, state["parameters"], strict=True):
                p.copy_(saved)
        optimizer.load_state_dict(state["optimizer"])
        if scheduler:
            scheduler.load_state_dict(state["scheduler"])
        logs, first_epoch = state["logs"], state["next_epoch"]
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        del state
    for epoch in range(first_epoch, args.epochs):
        order = training_order(train, args.oversample, 42+epoch)
        rng = random.Random(42+epoch)
        pool = train
        if args.noise_policy == "clean":
            pool = clean
            order = training_order(pool, args.oversample, 42+epoch)
            order = rng.choices(order, k=len(train))
        elif args.noise_policy == "downweight":
            weights = [0.25 if train[i]["name"] in suspect else 1 for i in order]
            order = rng.choices(order, weights=weights, k=len(train))
        if args.smoke:
            order = order[:args.accumulate]
        for start_idx in range(0, len(order), args.accumulate):
            step_start = time.monotonic()
            indexes = order[start_idx:start_idx+args.accumulate]
            total = 0
            edge = rng.choice(args.train_edges) if args.train_edges else args.edge
            for idx in indexes:
                row = pool[idx]
                transformed = None
                if args.packed:
                    transformed = packed_sample(row, edge, args.sensor_edge, rng)
                elif args.augment or args.tile_prob:
                    transformed = training_sample(row, pool, edge=edge, operations=args.augment, rng=rng, sensor_edge=args.sensor_edge,
                        tile_prob=args.tile_prob, tile_overlap=args.tile_overlap, tile_min_vis=args.tile_min_vis)
                if args.dynamic_query or args.bidirectional_order:
                    if args.bidirectional_order:
                        from cp21b import bidirectional_query as ordered_query
                    else:
                        from sft_data import ordered_query
                    prompt, answer = ordered_query(transformed[1] if transformed else row["answer"], rng)
                    row = dict(row, prompt=prompt, answer=answer)
                    if transformed:
                        transformed = transformed[0], answer
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = loss_on(model, processor, row, edge, transformed, args.pseudocolor, args.sensor_edge, args.coord_loss_weight)
                (loss / len(indexes)).backward()
                total += loss.detach().item()
            torch.nn.utils.clip_grad_norm_(optimized, 1.0, error_if_nonfinite=True)
            lr = optimizer.param_groups[0]["lr"]
            optimizer.step()
            if scheduler:
                scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            seen = (logs[-1]['images'] if logs else 0) + len(indexes)
            logs.append(dict(images=seen, lr=lr, train_loss=total/len(indexes), step_seconds=time.monotonic()-step_start,
                             images_per_second=seen/(time.monotonic()-start),
                             peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30))
            if len(logs)%10 == 0 or start_idx == 0 or ((args.packed or args.coord_loss_weight) and len(logs) <= 25):
                print(logs[-1], flush=True)
                write_json(args.output/"training.json", logs)
        model.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            subset = val[:1] if args.smoke else val
            if subset:
                logs[-1]["val_loss"] = sum(loss_on(model, processor, row, args.edge, color=args.pseudocolor, sensor_edge=args.sensor_edge).item() for row in subset)/len(subset)
        write_json(args.output/"training.json", logs)
        if resume:
            temporary = checkpoint.with_suffix(".tmp")
            torch.save(dict(parameters=[p.detach() for p in optimized], optimizer=optimizer.state_dict(),
                            scheduler=scheduler.state_dict() if scheduler else None, logs=logs,
                            next_epoch=epoch+1, cpu_rng=torch.get_rng_state(),
                            cuda_rng=torch.cuda.get_rng_state()), temporary)
            temporary.replace(checkpoint)
        model.train()
    for parent, name, layer in patches:
        setattr(parent, name, layer.merge())
    if not args.smoke:
        model.eval().to(torch.bfloat16).save_pretrained(args.output/"merged")
        processor.save_pretrained(args.output/"merged")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base", type=Path, required=True)
    cli.add_argument("--data", type=Path, default=Path("runs/sft-data"))
    cli.add_argument("--all-train", action="store_true", help="Use the complete official Train2000 without a holdout")
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--rank", type=int, default=16)
    cli.add_argument("--lr", type=float, default=1e-4)
    cli.add_argument("--epochs", type=int, default=1)
    cli.add_argument("--accumulate", type=int, default=4)
    cli.add_argument("--edge", type=int, default=960)
    cli.add_argument("--sensor-edge", type=int)
    cli.add_argument("--augment", nargs="*", choices=["geometry","noise","mosaic","flip"], default=[])
    cli.add_argument("--oversample", action="store_true")
    cli.add_argument("--pseudocolor", action="store_true")
    cli.add_argument("--scope", choices=["lora","vision","full"], default="lora")
    cli.add_argument("--audit", type=Path)
    cli.add_argument("--noise-policy", choices=["all","clean","downweight"], default="all")
    cli.add_argument("--smoke", action="store_true")
    cli.add_argument("--resume-epochs", action="store_true", help="Save and resume completed training epochs")
    cli.add_argument("--mlp", action="store_true")
    cli.add_argument("--cosine", action="store_true")
    cli.add_argument("--bidirectional-order", action="store_true")
    cli.add_argument("--coord-loss-weight", action="store_true")
    cli.add_argument("--dynamic-query", action="store_true")
    cli.add_argument("--train-edges", type=int, nargs="+")
    cli.add_argument("--tile-prob", type=float, default=0.)
    cli.add_argument("--tile-overlap", type=float, default=.25)
    cli.add_argument("--tile-min-vis", type=float, default=.60)
    cli.add_argument("--packed", action="store_true")
    run(cli.parse_args())
