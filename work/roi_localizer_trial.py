"""Learn class-agnostic small-box offsets from jittered Train2000 labels."""

from __future__ import annotations

import argparse
import json
from math import exp, log
from pathlib import Path
import random

from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from goal_candidate import is_small, scene_folds, score, small_box_coverage
from roi_verifier_trial import crop, embed, ensemble, ground_truth_groups, load_backbone, TRAIN_ROOT, WORK


def aspect(width, height):
    side = max(width, height)
    return (log(width / side), log(height / side))


def training_samples(annotations):
    rng = random.Random(173)
    for name, rows in ground_truth_groups(annotations).items():
        with Image.open(TRAIN_ROOT / "visible" / name) as source:
            image = source.convert("RGB")
        area = image.width * image.height
        for row in rows:
            x, y, width, height = row["bbox"]
            if width * height > 0.0035 * area:
                continue
            cx, cy = x + width / 2, y + height / 2
            for _ in range(2):
                px = cx + rng.uniform(-0.23, 0.23) * width
                py = cy + rng.uniform(-0.23, 0.23) * height
                pw = width * exp(rng.uniform(-0.35, 0.35))
                ph = height * exp(rng.uniform(-0.35, 0.35))
                side = max(pw, ph)
                target = ((cx - px) / side, (cy - py) / side, log(width / pw), log(height / ph))
                yield (aspect(pw, ph), target), crop(image, px, py, pw, ph)


def validation_samples(paths, predictions):
    for path in paths:
        with Image.open(path) as source:
            image = source.convert("RGB")
        for index, row in enumerate(predictions[path.stem]):
            if row[5] < 0.015 or not is_small(row[1:5]):
                continue
            x1, y1, x2, y2 = row[1:5]
            px, py = (x1 + x2) * image.width / 2, (y1 + y2) * image.height / 2
            pw, ph = (x2 - x1) * image.width, (y2 - y1) * image.height
            yield (path.stem, index, image.size, (px, py, pw, ph)), crop(image, px, py, pw, ph)


def head(width):
    return nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 96), nn.SiLU(),
                         nn.Dropout(0.10), nn.Linear(96, 4))


def train(args, backbone, device):
    tags, features = embed(training_samples(args.annotations), backbone, device, spatial=True)
    aspects, targets = zip(*tags)
    loader = DataLoader(TensorDataset(features, torch.tensor(aspects), torch.tensor(targets)),
                        batch_size=192, shuffle=True)
    model = head(features.shape[1] + 2).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0008)
    criterion = nn.SmoothL1Loss(beta=0.06)
    for epoch in range(1, args.epochs + 1):
        average = 0.0
        for batch, box_shape, offsets in loader:
            inputs = torch.cat((batch.to(device, torch.float32), box_shape.to(device)), dim=1)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(inputs), offsets.to(device))
            loss.backward()
            optimizer.step()
            average += loss.item()
        if epoch in (1, args.epochs):
            print(f"epoch {epoch}/{args.epochs}, loss={average / len(loader):.5f}", flush=True)
    torch.save({"model": model.cpu().state_dict(), "width": features.shape[1] + 2}, args.output)


def refine(image_size, proposal, offset, weight):
    image_width, image_height = image_size
    px, py, pw, ph = proposal
    dx, dy, lw, lh = offset
    side = max(pw, ph)
    cx, cy = px + weight * dx * side, py + weight * dy * side
    width, height = pw * exp(weight * lw), ph * exp(weight * lh)
    return [max(0.0, (cx - width / 2) / image_width), max(0.0, (cy - height / 2) / image_height),
            min(1.0, (cx + width / 2) / image_width), min(1.0, (cy + height / 2) / image_height)]


def validate(args, backbone, device):
    paths = ensemble.files("val")
    initial = json.loads(args.predictions.read_text(encoding="utf-8"))
    if set(initial) != {path.stem for path in paths}:
        raise ValueError("The predictions must cover the fixed 400-image validation split")
    checkpoint = torch.load(args.output, map_location="cpu", weights_only=True)
    model = head(checkpoint["width"])
    model.load_state_dict(checkpoint["model"])
    model.eval()
    tags, features = embed(validation_samples(paths, initial), backbone, device, spatial=True)
    aspects = torch.tensor([aspect(proposal[2], proposal[3]) for _, _, _, proposal in tags])
    with torch.inference_mode():
        offsets = model(torch.cat((features.float(), aspects), dim=1)).clamp(-0.30, 0.30).tolist()
    truth = ensemble.labels()
    halves = scene_folds(truth)
    print("reference", score(initial, truth, halves), small_box_coverage(initial, truth), flush=True)
    for weight in (0.35, 0.65):
        updated = {name: [row.copy() for row in rows] for name, rows in initial.items()}
        for (name, index, size, proposal), offset in zip(tags, offsets):
            box = refine(size, proposal, offset, weight)
            if box[0] < box[2] and box[1] < box[3]:
                updated[name][index][1:5] = box
        print(f"weight={weight:.2f}", score(updated, truth, halves), small_box_coverage(updated, truth), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "validate"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--backbone", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, default=WORK / "splits-coco-goal" / "train.json")
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="Small-box regression checkpoint")
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()
    if args.action == "train" and (args.output.exists() or args.epochs < 1):
        parser.error("Training requires a new checkpoint path and positive epoch count")
    if args.action == "validate" and not args.predictions:
        parser.error("Validation requires the incumbent validation predictions")
    torch.manual_seed(173)
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    backbone = load_backbone(args.backbone, device)
    if args.action == "train":
        train(args, backbone, device)
    else:
        validate(args, backbone, device)


if __name__ == "__main__":
    main()
