"""Fine-tune the Salience-DETR detection layers on the fixed competition split."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import sys
from time import perf_counter

from PIL import Image
import torch
from torchvision.transforms import functional as F

from preflight_salience_convnext import ROOT, build_model

sys.path.insert(0, str(ROOT))
import ensemble


class FixedSplit(torch.utils.data.Dataset):
    def __init__(self, annotations, image_root):
        data = json.loads(annotations.read_text(encoding="utf-8"))
        self.images = data["images"]
        self.image_root = image_root
        self.objects = defaultdict(list)
        for row in data["annotations"]:
            self.objects[row["image_id"]].append(row)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        row = self.images[index]
        with Image.open(self.image_root / row["file_name"]) as source:
            image = F.pil_to_tensor(source.convert("RGB"))
        height, width = image.shape[-2:]
        scale = 896 / max(height, width)
        new_height, new_width = int(height * scale), int(width * scale)
        items = self.objects[row["id"]]
        boxes = torch.tensor([[x, y, x + w, y + h] for x, y, w, h in (obj["bbox"] for obj in items)],
                             dtype=torch.float32).reshape(-1, 4)
        boxes *= torch.tensor([new_width / width, new_height / height] * 2)
        image = F.resize(image, [new_height, new_width], antialias=True)
        if random.random() < 0.5:
            image = F.hflip(image)
            boxes[:, [0, 2]] = new_width - boxes[:, [2, 0]]
        image = F.normalize(image.float() / 255, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        labels = torch.tensor([obj["category_id"] for obj in items], dtype=torch.long)
        return image, {"boxes": boxes, "labels": labels}


@torch.inference_mode()
def predict(model, device, paths, *, progress=False):
    model.eval()
    rows = {}
    for index, path in enumerate(paths, start=1):
        with Image.open(path) as source:
            image = F.pil_to_tensor(source.convert("RGB")).to(device)
        height, width = image.shape[-2:]
        item = model([image])[0]
        coords = (item["boxes"] / item["boxes"].new_tensor([width, height] * 2)).clamp(0, 1).tolist()
        if not torch.isfinite(item["scores"]).all() or not torch.isfinite(item["boxes"]).all():
            raise RuntimeError(f"Non-finite prediction for {path.stem}")
        rows[path.stem] = [[label, *box, score] for label, box, score in
                           zip(item["labels"].tolist(), coords, item["scores"].tolist())
                           if box[2] > box[0] and box[3] > box[1] and score >= 0.001]
        if progress and index % 100 == 0:
            print(f"Salience-DETR: {index}/{len(paths)}", flush=True)
    return rows


def validate(model, device):
    rows = predict(model, device, ensemble.files("val"))
    truth = ensemble.labels()
    if len(rows) != 400 or rows.keys() != truth.keys():
        raise ValueError("Validation output does not match the official split")
    return rows, ensemble.average_precision(rows, truth)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(456)
    random.seed(456)
    device = torch.device("cuda:0")
    model = build_model(args.checkpoint).to(device)
    loader = torch.utils.data.DataLoader(
        FixedSplit(ROOT / "work/splits-coco-goal/train.json", ROOT / "data/Train2000/visible"),
        batch_size=None, shuffle=True, num_workers=0,
    )
    parameters = {name: param for name, param in model.named_parameters() if param.requires_grad}
    optimizer = torch.optim.AdamW(parameters.values(), lr=7.5e-5, weight_decay=1e-4)
    total_steps = args.epochs * len(loader)
    scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.05, total_iters=150)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps - 150, eta_min=1e-5)
    schedule = torch.optim.lr_scheduler.SequentialLR(optimizer, [scheduler, cosine], milestones=[150])
    print(f"Train images={len(loader)}; trainable parameters={sum(p.numel() for p in parameters.values())}", flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        model.backbone.eval()
        started = perf_counter()
        for step, (image, target) in enumerate(loader, start=1):
            if not len(target["labels"]):
                continue
            optimizer.zero_grad(set_to_none=True)
            losses = model([image.to(device)], [{key: value.to(device) for key, value in target.items()}])
            loss = sum(losses.values())
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {epoch}, step {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters.values(), 0.1, error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            if step == 1 or step % 50 == 0:
                print(f"epoch {epoch}/{args.epochs} step {step}/{len(loader)} loss {float(loss):.5f} "
                      f"elapsed {perf_counter()-started:.1f}s", flush=True)
        predictions, ap = validate(model, device)
        with (args.output / f"epoch{epoch}.val.json").open("x", encoding="utf-8") as handle:
            json.dump(predictions, handle, separators=(",", ":"))
        state = {key: value.cpu() for key, value in model.state_dict().items() if not key.startswith("backbone.")}
        torch.save({"model": state, "optimizer": optimizer.state_dict(), "schedule": schedule.state_dict(),
                    "epoch": epoch, "val": ap}, args.output / f"epoch{epoch}.pth")
        print(f"epoch {epoch}/{args.epochs} val {ap:.6f}", flush=True)


if __name__ == "__main__":
    main()
