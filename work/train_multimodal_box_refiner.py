"""Compare RGB and RGB/IR/depth refinements for small boxes on the fixed split."""

import argparse
import json
from math import exp, log
from pathlib import Path
import random

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from evaluate_codetr_candidate import WORK, ensemble, scene_folds, small75
from evaluate_small_medoid import metrics
from goal_candidate import is_small
from roi_localizer_trial import aspect, refine
from roi_verifier_trial import TRAIN_ROOT, ground_truth_groups


def open_modalities(name):
    images = []
    for directory, mode in (("visible", "RGB"), ("infrared", "L"), ("depth", None)):
        with Image.open(TRAIN_ROOT / directory / name) as source:
            images.append(source.convert(mode or ("F" if source.mode.startswith("I") else "L")))
    if any(image.size != images[0].size for image in images):
        raise ValueError(f"Mismatched modality sizes for {name}")
    return images


def tensor_crop(images, proposal):
    cx, cy, width, height = proposal
    crop = (int(np.floor(cx - width)), int(np.floor(cy - height)),
            int(np.ceil(cx + width)), int(np.ceil(cy + height)))
    rgb, ir, depth = (np.array(image.crop(crop).resize((32, 32), Image.Resampling.NEAREST)) for image in images)
    mask = depth > 0 if images[2].mode == "F" else np.ones(depth.shape, dtype=bool)
    return np.concatenate((np.moveaxis(rgb, -1, 0) / 255, ir[None] / 255,
                           depth[None] / (20000 if images[2].mode == "F" else 255), mask[None])).astype(np.float32)


def training_data(annotations):
    rng = random.Random(173)
    patches, shapes, targets = [], [], []
    for index, (name, rows) in enumerate(ground_truth_groups(annotations).items(), 1):
        images = open_modalities(name)
        image_width, image_height = images[0].size
        for row in rows:
            x, y, w, h = row["bbox"]
            if min(w, h) < 2 or not is_small([0, 0, w / image_width, h / image_height]):
                continue
            cx, cy = x + w / 2, y + h / 2
            for _ in range(3):
                px, py = cx + rng.uniform(-0.2, 0.2) * w, cy + rng.uniform(-0.2, 0.2) * h
                pw, ph = w * exp(rng.uniform(-0.3, 0.3)), h * exp(rng.uniform(-0.3, 0.3))
                side = max(pw, ph)
                patches.append(tensor_crop(images, (px, py, pw, ph)))
                shapes.append(aspect(pw, ph))
                targets.append(((cx - px) / side, (cy - py) / side, log(w / pw), log(h / ph)))
        if index % 400 == 0:
            print(f"Prepared {index} training images and {len(patches)} crops", flush=True)
    return TensorDataset(torch.from_numpy(np.stack(patches)), torch.tensor(shapes), torch.tensor(targets))


class Refiner(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(6, 16, 3, padding=1), nn.SiLU(), nn.AvgPool2d(2),
                                      nn.Conv2d(16, 24, 3, padding=1), nn.SiLU(), nn.AvgPool2d(2))
        self.output = nn.Sequential(nn.Linear(24 * 8 * 8 + 2, 64), nn.SiLU(), nn.Linear(64, 4))

    def forward(self, patches, shapes):
        return self.output(torch.cat((self.features(patches).flatten(1), shapes), dim=1))


def input_channels(patches, use_auxiliary):
    if use_auxiliary:
        return patches
    return torch.cat((patches[:, :3], torch.zeros_like(patches[:, 3:])), dim=1)


def train(samples, epochs, use_auxiliary):
    torch.manual_seed(173)
    loader = DataLoader(samples, batch_size=128, shuffle=True, generator=torch.Generator().manual_seed(173))
    model = Refiner()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    for epoch in range(1, epochs + 1):
        total = 0.0
        for patches, shapes, targets in loader:
            optimizer.zero_grad(set_to_none=True)
            predicted = model(input_channels(patches, use_auxiliary), shapes)
            loss = nn.functional.smooth_l1_loss(predicted, targets, beta=0.06)
            loss.backward()
            optimizer.step()
            total += loss.item()
        print(f"auxiliary={use_auxiliary} epoch={epoch}/{epochs} loss={total / len(loader):.6f}", flush=True)
    return model.eval()


def validation_data(reference):
    for path in ensemble.files("val"):
        images = open_modalities(path.name)
        iw, ih = images[0].size
        proposals, patches, indices = [], [], []
        for index, row in enumerate(reference[path.stem]):
            if row[5] < 0.015 or not is_small(row[1:5]):
                continue
            x1, y1, x2, y2 = row[1:5]
            proposal = ((x1 + x2) * iw / 2, (y1 + y2) * ih / 2, (x2 - x1) * iw, (y2 - y1) * ih)
            if min(proposal[2:]) < 2:
                continue
            proposals.append(proposal)
            patches.append(tensor_crop(images, proposal))
            indices.append(index)
        if patches:
            shapes = torch.tensor([aspect(pw, ph) for _, _, pw, ph in proposals])
            yield path.stem, (iw, ih), indices, proposals, torch.from_numpy(np.stack(patches)), shapes


@torch.inference_mode()
def evaluate(reference, rgb, multimodal):
    predictions = [{name: [row.copy() for row in rows] for name, rows in reference.items()} for _ in range(2)]
    moved = 0
    for name, size, indices, proposals, patches, shapes in validation_data(reference):
        moved += len(indices)
        for index, (model, output) in enumerate(zip((rgb, multimodal), predictions)):
            offsets = model(input_channels(patches, bool(index)), shapes).clamp(-0.3, 0.3).tolist()
            for row, proposal, offset in zip(indices, proposals, offsets):
                bounds = refine(size, proposal, offset, 0.5)
                if bounds[0] < bounds[2] and bounds[1] < bounds[3]:
                    output[name][row][1:5] = bounds
    return predictions, moved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=6)
    args = parser.parse_args()
    if args.epochs < 1 or args.output.exists():
        parser.error("Use a new output directory and at least one epoch")
    torch.set_num_threads(3)
    args.output.mkdir(parents=True)
    manifest = json.loads((WORK / "candidates/COSWIN-AGREE-53790/candidate-manifest.json").read_text(encoding="utf-8"))
    reference = json.loads(Path(manifest["validation_predictions"]).read_text(encoding="utf-8"))
    truth = ensemble.labels()
    if len(truth) != 400 or truth.keys() != reference.keys():
        raise ValueError("Fixed validation split did not match the incumbent")
    folds = scene_folds(truth)
    samples = training_data(WORK / "splits-coco-goal/train.json")
    rgb = train(samples, args.epochs, use_auxiliary=False)
    multimodal = train(samples, args.epochs, use_auxiliary=True)
    for name, model in (("rgb", rgb), ("multimodal", multimodal)):
        torch.save(model.state_dict(), args.output / f"{name}.pt")
    predictions, moved = evaluate(reference, rgb, multimodal)
    report = {"training_crops": len(samples), "refined_proposals": moved}
    for name, prediction in zip(("reference", "rgb", "multimodal"), (reference, *predictions)):
        report[name] = {**metrics(prediction, truth, folds), "small75": small75(prediction, truth)}
    baseline = manifest["validation"]
    if any(abs(report["reference"][key] - baseline[key]) > 1e-9 for key in ("val", "A", "B", "small75")):
        raise ValueError("The official-best control did not reproduce")
    for name, prediction in zip(("rgb", "multimodal"), predictions):
        row = report[name]
        row["passed"] = (row["val"] >= baseline["val"] + 0.002 and row["A"] >= baseline["A"]
                         and row["B"] >= baseline["B"] and row["small75"] > baseline["small75"])
        if row["passed"]:
            (args.output / f"{name}.val.json").write_text(json.dumps(prediction, separators=(",", ":")), encoding="utf-8")
    (args.output / "validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
