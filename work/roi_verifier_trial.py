"""Train a crop classifier and verify confidence re-ranking on Train2000."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from goal_candidate import scene_folds, score
from rtdetr_trial import NAMES, TRAIN_ROOT, WORK, RTDetrV2Config, RTDetrV2ForObjectDetection, ensemble


PATCH_SIZE = 128


def crop(image, x, y, width, height, rng=None):
    side = max(width, height) * 1.4
    if rng is not None:
        x += width * rng.uniform(-0.09, 0.09)
        y += height * rng.uniform(-0.09, 0.09)
        side *= rng.uniform(0.90, 1.15)
    left, top = int(np.floor(x - side / 2)), int(np.floor(y - side / 2))
    right, bottom = int(np.ceil(x + side / 2)), int(np.ceil(y + side / 2))
    patch = image.crop((left, top, right, bottom)).resize((PATCH_SIZE, PATCH_SIZE), Image.Resampling.BILINEAR)
    return np.asarray(patch)


def ground_truth_groups(annotation_path):
    """Group repeated sampler rows by file so each GT box is represented once."""
    data = json.loads(annotation_path.read_text(encoding="utf-8"))
    images = {image["id"]: image["file_name"] for image in data["images"]}
    first_index = {}
    for image_id, name in images.items():
        first_index.setdefault(name, image_id)
    boxes = defaultdict(list)
    for row in data["annotations"]:
        name = images[row["image_id"]]
        if first_index[name] == row["image_id"]:
            boxes[name].append(row)
    return boxes


def training_samples(annotation_path):
    boxes = ground_truth_groups(annotation_path)
    rng = random.Random(17)
    for name, rows in boxes.items():
        with Image.open(TRAIN_ROOT / "visible" / name) as source:
            image = source.convert("RGB")
        for row in rows:
            x, y, width, height = row["bbox"]
            yield row["category_id"], crop(image, x + width / 2, y + height / 2, width, height, rng)


def validation_samples(paths, predictions):
    for path in paths:
        with Image.open(path) as source:
            image = source.convert("RGB")
        for index, row in enumerate(predictions[path.stem]):
            _, x1, y1, x2, y2, confidence = row
            if confidence >= 0.01:
                width = (x2 - x1) * image.width
                height = (y2 - y1) * image.height
                yield (path.stem, index), crop(image, (x1 + x2) * image.width / 2,
                                               (y1 + y2) * image.height / 2, width, height)


def load_backbone(weights, device):
    config = RTDetrV2Config.from_pretrained(
        WORK / "external" / "rtdetr-v2-r18", local_files_only=True, num_labels=len(NAMES),
    )
    detector = RTDetrV2ForObjectDetection(config)
    detector.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True)["model"])
    return detector.model.backbone.model.eval().to(device)


def embed(samples, backbone, device, batch_size=48, spatial=False):
    patches = []
    tags = []
    chunks = []
    started = perf_counter()
    with torch.no_grad():
        for tag, patch in samples:
            tags.append(tag)
            patches.append(patch)
            if len(patches) == batch_size:
                chunks.append(embed_batch(patches, backbone, device, spatial))
                patches.clear()
                if len(chunks) % 50 == 0:
                    print(f"Embedded {len(tags)} crops in {perf_counter() - started:.1f}s", flush=True)
        if patches:
            chunks.append(embed_batch(patches, backbone, device, spatial))
    return tags, torch.cat(chunks)


def embed_batch(patches, backbone, device, spatial=False):
    pixels = torch.from_numpy(np.stack(patches)).permute(0, 3, 1, 2).to(device, torch.float32).div_(255)
    features = backbone(pixels).feature_maps
    if spatial:
        return nn.functional.adaptive_avg_pool2d(features[-2], (4, 4)).flatten(1).to("cpu", torch.float16)
    return torch.cat([feature.mean(dim=(2, 3)) for feature in features[-2:]], dim=1).cpu()


def classifier(width):
    return nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 128), nn.SiLU(),
                         nn.Dropout(0.15), nn.Linear(128, len(NAMES)))


def train(args, backbone, device):
    labels, features = embed(training_samples(args.annotations), backbone, device)
    labels = torch.tensor(labels, dtype=torch.long)
    counts = torch.bincount(labels, minlength=len(NAMES))
    if not counts.min():
        raise ValueError("The crop training split must cover every class")
    loader = DataLoader(TensorDataset(features, labels), batch_size=256, shuffle=True)
    model = classifier(features.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss(weight=counts.float().rsqrt().to(device), label_smoothing=0.05)
    for epoch in range(1, args.epochs + 1):
        average = 0.0
        for batch, targets in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch.to(device)), targets.to(device))
            loss.backward()
            optimizer.step()
            average += loss.item()
        if epoch in (1, args.epochs):
            print(f"epoch {epoch}/{args.epochs}, loss={average / len(loader):.5f}", flush=True)
    torch.save({"model": model.cpu().state_dict(), "width": features.shape[1], "counts": counts}, args.output)


def validate(args, backbone, device):
    paths = ensemble.files("val")
    initial = json.loads(args.predictions.read_text(encoding="utf-8"))
    if set(initial) != {path.stem for path in paths}:
        raise ValueError("The predictions must cover the fixed 400-image validation split")
    checkpoint = torch.load(args.output, map_location="cpu", weights_only=True)
    model = classifier(checkpoint["width"])
    model.load_state_dict(checkpoint["model"])
    model.eval()
    tags, features = embed(validation_samples(paths, initial), backbone, device)
    with torch.inference_mode():
        probabilities = model(features).softmax(1)
        ratios = ((probabilities + 0.03) / (probabilities.amax(1, keepdim=True) + 0.03)).sqrt()

    truth = ensemble.labels()
    folds = scene_folds(truth)
    print("reference", score(initial, truth, folds), flush=True)
    for scope in ("rare", "all"):
        updated = {name: [row.copy() for row in rows] for name, rows in initial.items()}
        for (name, index), ratio in zip(tags, ratios):
            row = updated[name][index]
            label = int(row[0])
            if scope == "all" or checkpoint["counts"][label].item() < 250:
                row[5] *= 0.60 + 0.40 * ratio[label].item()
        print(scope, score(updated, truth, folds), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "validate"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--backbone", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, default=WORK / "splits-coco-goal" / "train.json")
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="Crop classifier checkpoint")
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()
    if args.action == "train" and (args.output.exists() or args.epochs < 1):
        parser.error("Training requires a new checkpoint path and positive epoch count")
    if args.action == "validate" and not args.predictions:
        parser.error("Validation requires the incumbent validation predictions")
    torch.manual_seed(17)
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
