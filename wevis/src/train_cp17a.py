"""Train or CPU-smoke-test a CP6-aligned trimodal detector."""
import argparse
from copy import deepcopy
from functools import partial
import gc
import math
import os
from pathlib import Path
import random
import time
from statistics import median

import torch
from torch.utils.data import DataLoader

from cp17_detector import ROOT, Samples, batch, build, predict, write_cache, save, module_meta, yolo_size
from metrics import evaluate_map


class ModelEMA:
    def __init__(self, model):
        self.model = deepcopy(model).eval().requires_grad_(False)
        self.updates = 0

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        decay = .9998 * (1 - math.exp(-self.updates/2000))
        source = model.state_dict()
        for key, value in self.model.state_dict().items():
            if value.is_floating_point():
                value.lerp_(source[key], 1-decay)
            else:
                value.copy_(source[key])


def yolo_optimizer(model, args):
    layers = model.net.model
    if (len(layers) != 24 or len(model.net.yaml["backbone"]) != 11
            or type(layers[-1]).__name__ != "Detect"):
        raise ValueError("Unexpected YOLO11x layout")
    rates = dict(backbone=args.backbone_lr, neck=getattr(args, "neck_lr", None),
                 head=getattr(args, "head_lr", None), sensor=args.sensor_lr)
    groups = []
    seen = set()
    for role, modules in (("backbone", [layers[0].rgb, *list(layers)[1:11]]),
                          ("neck", list(layers)[11:23]), ("head", [layers[23]]),
                          ("sensor", [model.sensor])):
        lr = args.lr if rates[role] is None else rates[role]
        buckets = {}
        for module in modules:
            for name, param in module.named_parameters(remove_duplicate=False):
                if not param.requires_grad:
                    continue
                if id(param) in seen:
                    raise ValueError(f"Duplicate parameter in {role}: {name}")
                seen.add(id(param))
                wd = 0. if param.ndim <= 1 or name.endswith(".bias") else .000125
                buckets.setdefault(wd, []).append(param)
        if not buckets and not (role == "sensor" and model.rgb_only):
            raise ValueError(f"Empty YOLO parameter group: {role}")
        count = sum(map(len, buckets.values()))
        total = sum(p.numel() for params in buckets.values() for p in params)
        print(f"{role}: lr={lr:g} tensors={count} params={total}", flush=True)
        groups.extend(dict(role=role, params=params, lr=lr, base_lr=lr, weight_decay=wd)
                      for wd, params in buckets.items())
    if seen != {id(p) for p in model.parameters() if p.requires_grad}:
        raise ValueError("Incomplete YOLO parameter coverage")
    return torch.optim.AdamW(groups, foreach=False)


def clip_limit(args):
    return getattr(args, "clip_grad_norm", 10.) if getattr(args, "family", "a") == "b" else .1


def optimizer(model, args):
    if getattr(args, "family", "a") == "b":
        return yolo_optimizer(model, args)
    groups = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "sensor." in name:
            lr = args.sensor_lr
        elif ".dinov3." in name:
            lr = args.backbone_lr
        else:
            lr = args.lr
        wd = 0. if param.ndim <= 1 or name.endswith(".bias") else .000125
        groups.setdefault((lr, wd), []).append(param)
    return torch.optim.AdamW([dict(params=params, lr=lr, base_lr=lr, weight_decay=wd)
                              for (lr, wd), params in groups.items()], foreach=False)


def schedule(step, per_epoch, epochs):
    if step < per_epoch:
        return (step+1)/per_epoch
    progress = (step-per_epoch+1) / max(1, (epochs-1)*per_epoch)
    return .05 + .475*(1+math.cos(math.pi*min(1., progress)))


def fp32(value):
    if isinstance(value, torch.Tensor):
        return value.float() if value.is_floating_point() else value
    if isinstance(value, dict):
        return {k: fp32(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(fp32(v) for v in value)
    return value


def accumulate(model, criterion, images, targets, micro, device, amp, epoch):
    total = 0.
    for i in range(0, len(images), micro):
        x = images[i:i+micro].to(device)
        gt = [{k: v.to(device) for k, v in row.items()} for row in targets[i:i+micro]]
        with torch.autocast(device, dtype=torch.bfloat16, enabled=amp == "bf16"):
            outputs = model(x, gt)
        loss = sum(criterion(fp32(outputs), gt, epoch=epoch).values()) * len(gt)/len(images)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite loss")
        loss.backward()
        total += loss.item()
    return total


def update(model, criterion, opt, ema, images, gt, args, epoch, factor, device, stats=None):
    for group in opt.param_groups:
        group["lr"] = group["base_lr"] * factor
    # Restore running statistics if an unfinished accumulation window must be replayed.
    buffers = {k: v.clone() for k, v in model.named_buffers()
               if k.endswith(("running_mean", "running_var", "num_batches_tracked"))}
    while True:
        opt.zero_grad(set_to_none=True)
        try:
            loss = accumulate(model, criterion, images, gt, args.micro, device, args.amp, epoch)
            break
        except torch.OutOfMemoryError:
            if device != "cuda" or args.micro == 1:
                raise
        opt.zero_grad(set_to_none=True)
        for k, v in model.named_buffers():
            if k in buffers:
                v.copy_(buffers[k])
        gc.collect()
        torch.cuda.empty_cache()
        args.micro = max(1, args.micro//2)
        print(f"Retrying effective batch with microbatch {args.micro}", flush=True)
    grads = {}
    if args.dry_run:
        grads = {n: p.grad.norm().item() if p.grad is not None else 0.
                 for n, p in model.sensor.named_parameters()}
    limit = clip_limit(args)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), limit, error_if_nonfinite=True)
    if stats is not None:
        before = [p.detach().clone() for p in model.sensor.parameters()]
    opt.step()
    if stats is not None:
        delta = torch.cat([(p.detach()-old).flatten() for p, old in zip(model.sensor.parameters(), before)])
        stats.append((norm.item(), delta.norm().item()))
    ema.update(model)
    return loss, grads


def epoch_stats(stats, limit):
    norms, deltas = zip(*stats)
    return dict(grad_norm_median=median(norms), clip_grad_norm=limit,
                clip_hit_rate=sum(n > limit for n in norms)/len(norms),
                sensor_update_norm_median=median(deltas))


def construct(args, device, probe=None):
    if args.family == "a":
        model, criterion = build(args.rgb_only)
        return model.to(device), criterion.to(device)
    from cp17_yolo import build as build_yolo, YoloLoss
    model, _ = build_yolo(args.rgb_only, probe)
    model.to(device)
    return model, YoloLoss(model)


def metrics(cache, samples):
    return evaluate_map([cache[Path(n).stem] for n, _, _ in samples], [gt for _, _, gt in samples])


def dry_run(args):
    torch.set_num_threads(2)
    samples = Samples("train", args.fold)[:2]
    heldout = Samples("val", args.fold)
    val = [next(s for s in heldout if s[1]["width"] <= 700),
           next(s for s in heldout if s[1]["width"] > 700)]
    images, gt = batch(samples, args.dry_size, yolo=args.family == "b")
    for crop, mosaic in [(1., 0.), (0., 1.)]:
        augmented, labels = batch(samples * 2, args.dry_size, augment=True, crop_prob=crop,
                                  mosaic_prob=mosaic, yolo=args.family == "b")
        mask = augmented[:, 5]
        if not ((mask == -1) | (mask == 1) | (mask == 0)).all():
            raise ValueError("Invalid transformed depth mask")
        if not all(torch.isfinite(t["boxes"]).all() and (t["boxes"][:, 2:] > 0).all() for t in labels):
            raise ValueError("Invalid augmented boxes")
    model, criterion = construct(args, "cpu", images)
    model.eval()
    with torch.no_grad():
        ref, actual = model.rgb(images[:, :3]), model(images)
        if args.family == "a":
            errors = {k: (ref[k]-actual[k]).abs().max().item() for k in ("pred_logits", "pred_boxes")}
        else:
            errors = {"scores": (ref[0][:, 4:]-actual[0][:, 4:]).abs().max().item(),
                      "boxes": (ref[0][:, :4]-actual[0][:, :4]).abs().max().item(),
                      "coco80": model.coco_probe_error}
    if not max(errors.values()) < 1e-6:
        raise ValueError(errors)
    opt, ema = optimizer(model, args), ModelEMA(model)
    args.micro = 1
    model.train()
    losses, gradients = [], []
    for i in range(2):
        loss, grads = update(model, criterion, opt, ema, images, gt, args, 0,
                             schedule(i, 2, 2), "cpu")
        losses.append(loss)
        gradients.append(grads)
    if not args.rgb_only and not all(math.isfinite(v) and v > 0 for step_grads in gradients for v in step_grads.values()):
        raise ValueError(gradients)
    if schedule(3, 2, 2) != .05:
        raise AssertionError("Cosine endpoint")
    sizes = [args.dry_size] if isinstance(args.dry_size, tuple) else [args.dry_size, args.dry_size+32]
    cache = predict(ema.model, val, sizes, True, "cpu", sahi=True)
    write_cache(args.output / "dry-val.json", cache, val)
    save(args.output / "dry-meta.json", module_meta(args.family, args.rgb_only, True))
    result = dict(device="cpu", amp=args.amp, size=args.dry_size, rgb_error=errors,
                  loss=losses, gradients=gradients, ema_updates=ema.updates,
                  rows=list(map(len, cache.values())), val=metrics(cache, val))
    save(args.output / "dry-run.json", result)
    print(result, flush=True)


def checkpoint(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def train(args):
    samples, val = Samples("train", args.fold), Samples("val", args.fold)
    model, criterion = construct(args, "cuda")
    opt, ema = optimizer(model, args), ModelEMA(model)
    args.output.mkdir(parents=True, exist_ok=True)
    history = []
    effective = args.batch * args.grad_accum
    per_epoch = math.ceil(len(samples)/effective)
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        for key in ("family", "rgb_only", "fold"):
            if state[key] != getattr(args, key):
                raise ValueError(f"Incompatible resume {key}")
        model.load_state_dict(state["model"])
        ema.model.load_state_dict(state["ema"])
        ema.updates = state["updates"]
        opt.load_state_dict(state["optimizer"])
        history = state["history"]
        random.setstate(state["python_rng"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        args.micro = min(args.batch, state["micro"])
        del state
    for epoch in range(len(history), args.epochs):
        crop_prob = args.crop_prob if epoch < args.epochs-4 else 0.
        loader = DataLoader(samples, batch_size=effective, shuffle=True, num_workers=args.workers,
                            collate_fn=partial(batch, side=args.size, augment=True, crop_prob=crop_prob,
                                               mosaic_prob=args.mosaic_prob if epoch < args.epochs-args.close_mosaic else 0.,
                                               fixed_size=getattr(args, "fixed_size", False),
                                               yolo=args.family == "b"))
        model.train()
        total = 0.
        durations, losses = [], []
        stats = [] if args.family == "b" else None
        if args.probe_steps:
            torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        for step, (x, gt) in enumerate(loader):
            factor = schedule(epoch*per_epoch+step, per_epoch, args.epochs)
            loss, _ = update(model, criterion, opt, ema, x, gt, args, epoch, factor, "cuda", stats)
            total += loss
            if args.probe_steps:
                torch.cuda.synchronize()
                now = time.monotonic()
                durations.append(now - started)
                losses.append(loss)
                print(f"probe step={step+1} seconds={durations[-1]:.3f} loss={loss:.4f}", flush=True)
                if step + 1 == args.probe_steps:
                    save(args.output / "probe.json", dict(batch=args.batch, micro=args.micro,
                         grad_accum=args.grad_accum, seconds=durations, losses=losses,
                         peak_allocated=torch.cuda.max_memory_allocated(),
                         peak_reserved=torch.cuda.max_memory_reserved(), free=torch.cuda.mem_get_info()[0]))
                    return
                started = now
            if step % 25 == 0:
                print(f"epoch={epoch+1} update={step+1}/{per_epoch} loss={loss:.4f}", flush=True)
        score = metrics(predict(ema.model, val, [args.size], False, "cuda"), val)
        best = all(score["map50_95"] > r["map50_95"] for r in history)
        history.append(dict(epoch=epoch+1, loss=total/per_epoch, **score))
        if stats:
            history[-1].update(epoch_stats(stats, clip_limit(args)))
        state = dict(family=args.family, fold=args.fold, rgb_only=args.rgb_only, epoch=epoch+1,
                     ema=ema.model.state_dict())
        checkpoint(args.output / f"epoch-{epoch+1}.pt", state)
        if best:
            checkpoint(args.output / "best.pt", state)
        checkpoint(args.output / "last.pt", dict(state, model=model.state_dict(),
                   optimizer=opt.state_dict(), updates=ema.updates, history=history, micro=args.micro,
                   python_rng=random.getstate(), torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()))
        save(args.output / "history.json", history)
        print(history[-1], flush=True)


def main(family="a", *, gpu_context=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dry-run", action="store_true")
    size_type = yolo_size if family == "b" else int
    if family == "b":
        cli.add_argument("--fixed-size", action="store_true", help="Disable square scale jitter")
        cli.add_argument("--neck-lr", type=float)
        cli.add_argument("--head-lr", type=float)
        cli.add_argument("--clip-grad-norm", type=float, default=10.)
    cli.add_argument("--dry-size", type=size_type, default=320)
    cli.add_argument("--rgb-only", action="store_true")
    cli.add_argument("--size", type=size_type, default=1280)
    cli.add_argument("--fold", type=int, choices=range(5), default=0)
    cli.add_argument("--batch", type=int, default=2)
    cli.add_argument("--grad-accum", type=int)
    cli.add_argument("--amp", choices=("bf16", "off"), default="bf16")
    cli.add_argument("--epochs", type=int, default=20)
    cli.add_argument("--probe-steps", type=int, default=0)
    cli.add_argument("--workers", type=int, default=2)
    cli.add_argument("--crop-prob", type=float, default=.25)
    cli.add_argument("--close-mosaic", type=int, default=8 if family == "b" else 4)
    cli.add_argument("--mosaic-prob", type=float, default=0.)
    cli.add_argument("--backbone-lr", type=float, default=1.25e-5)
    cli.add_argument("--lr", type=float, default=1.5e-4)
    cli.add_argument("--sensor-lr", type=float, default=5e-4)
    cli.add_argument("--resume", type=Path)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    if family == "b" and not (0 < args.clip_grad_norm < math.inf):
        cli.error("--clip-grad-norm must be finite and positive")
    if args.batch < 1 or args.epochs < 1 or not all(0 <= p <= 1 for p in (args.crop_prob, args.mosaic_prob)):
        cli.error("Invalid training arguments")
    if args.grad_accum is None:
        args.grad_accum = max(1, math.ceil(8/args.batch))
    if args.grad_accum < 1:
        cli.error("--grad-accum must be positive")
    args.family, args.micro = family, args.batch
    args.output = args.output or (args.resume.parent if args.resume else ROOT/"runs"/
                  f"cp17{family}-fold{args.fold}-{'rgb' if args.rgb_only else 'tri'}")
    if args.dry_run:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    torch.manual_seed(456)
    random.seed(456)
    if args.dry_run:
        dry_run(args)
    else:
        from phase4_gpu import idle_gpu
        with (gpu_context or idle_gpu)():
            train(args)


if __name__ == "__main__":
    main()
