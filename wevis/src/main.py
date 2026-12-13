"""Train, evaluate and package predictions for the RGB/infrared/depth challenge."""

import argparse
import json
import math
import os
import random
import tempfile
import zipfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler

from data import CLASS_NAMES, TripletDataset, _read_labels, collate_batch, restore_predictions
from metrics import evaluate_map
from model import Detector, decode_predictions, detection_loss, fuse_flipped_heads


@contextmanager
def atomic_output(destination):
    """Replace the destination only after a complete checkpoint or ZIP is written."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=destination.parent, suffix=".tmp")
    os.close(fd)
    try:
        yield name
        os.replace(name, destination)
    finally:
        Path(name).unlink(missing_ok=True)


def open_dataset(root, image_size, *, labeled, augment=False):
    return TripletDataset(
        root / "visible", root / "infrared", root / "depth",
        label_dir=root / "labels" if labeled else None,
        image_size=image_size, augment=augment,
    )


def make_loader(dataset, args, *, shuffle=False, sampler=None):
    return DataLoader(
        dataset, batch_size=args.batch_size, shuffle=shuffle, sampler=sampler,
        num_workers=args.workers, collate_fn=collate_batch,
        pin_memory=args.device.type == "cuda",
    )


@torch.inference_mode()
def infer_dataset(model, loader, device, conf, iou, mirror_model=None):
    model.eval()
    for images, targets, metas in loader:
        images = images.to(device, non_blocking=True)
        outputs = model(images)
        if mirror_model is not None:
            outputs = fuse_flipped_heads(outputs, mirror_model(images.flip(-1)))
        batch = decode_predictions(outputs, conf_threshold=conf, iou_threshold=iou)
        for pred, target, meta in zip(batch, targets, metas, strict=True):
            yield restore_predictions(pred.cpu(), meta), target, meta


def validate(model, loader, device, conf, iou, mirror_model=None):
    predictions, annotations = [], []
    for pred, target, meta in infer_dataset(model, loader, device, conf, iou, mirror_model):
        predictions.append(pred)
        annotations.append(restore_predictions(target, meta))
    return evaluate_map(predictions, annotations)


def rare_class_sampler(dataset, indices):
    """Increase exposure to images containing classes present in <20% of training frames."""
    classes = [set(_read_labels(dataset.samples[i][3])[:, 0].long().tolist()) for i in indices]
    frequencies = np.bincount([cls for labels in classes for cls in labels],
                              minlength=len(CLASS_NAMES)) / len(indices)
    factors = np.clip(np.sqrt(0.2 / np.maximum(frequencies, 1 / len(indices))), 1, 4)
    weights = [max((factors[c] for c in labels), default=1.0) for labels in classes]
    return WeightedRandomSampler(weights, len(indices), replacement=True)


def train(args):
    if args.epochs < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("--epochs and --lr must be positive")
    if not 0 < args.val_fraction < 1:
        raise ValueError("--val-fraction must be between 0 and 1")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    train_data = open_dataset(args.data, args.image_size, labeled=True, augment=True)
    val_data = open_dataset(args.data, args.image_size, labeled=True)
    count = len(train_data)
    if count < 2:
        raise ValueError("training requires at least two labeled image groups for the split")
    if getattr(args, "fold_data", None):
        groups = json.loads((args.fold_data/"val.json").read_text())
        names = {r["name"] for r in groups}
        if len(names)!=400 or not names<=set(train_data.names):
            raise ValueError("Invalid fold validation names")
        val_indices = [i for i,n in enumerate(train_data.names) if n in names]
        train_indices = [i for i,n in enumerate(train_data.names) if n not in names]
        n_val=len(val_indices)
    else:
        indices = list(range(count))
        random.Random(args.seed).shuffle(indices)
        n_val = min(count - 1, max(1, round(count * args.val_fraction)))
        val_indices, train_indices = sorted(indices[:n_val]), sorted(indices[n_val:])
    quality_balanced = args.recipe == "quality-balanced"
    sampler = rare_class_sampler(train_data, train_indices) if quality_balanced else None
    train_loader = make_loader(Subset(train_data, train_indices), args, shuffle=sampler is None, sampler=sampler)
    val_loader = make_loader(Subset(val_data, val_indices), args)
    val_names = [val_data.names[i] for i in val_indices]
    print(f"device={args.device} train={len(train_indices)} val={n_val}", flush=True)

    model = Detector().to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.05,
    )
    best = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for images, targets, _ in train_loader:
            images = images.to(args.device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = detection_loss(model(images), targets, quality_aware=quality_balanced)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite training loss at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0, error_if_nonfinite=True)
            optimizer.step()
            total_loss += loss.item() * len(images)
        scheduler.step()
        metrics = validate(model, val_loader, args.device, args.conf, args.iou)
        score = metrics["map50_95"]
        print(
            f"epoch={epoch}/{args.epochs} loss={total_loss / len(train_indices):.4f} "
            f"mAP50={metrics['map50']:.4f} mAP50-95={score:.4f}", flush=True,
        )
        metadata = {
            "image_size": args.image_size, "epoch": epoch,
            "recipe": args.recipe, "seed": args.seed,
            "val_names": val_names, "map50_95": score, "conf": args.conf, "iou": args.iou,
        }
        checkpoint = {"model": model.state_dict(), "metadata": json.dumps(metadata)}
        with atomic_output(args.run_dir / "last.pt") as path:
            torch.save(checkpoint, path)
        if score > best:
            best = score
            with atomic_output(args.run_dir / "best.pt") as path:
                torch.save(checkpoint, path)
    print(f"best mAP50-95={best:.4f} weights={args.run_dir / 'best.pt'}")


def load_model(args, weights=None):
    checkpoint = torch.load(weights or args.weights, map_location="cpu", weights_only=True)
    model = Detector()
    model.load_state_dict(checkpoint["model"])
    return model.to(args.device).eval(), json.loads(checkpoint["metadata"])


def load_mirror_model(args, model, checkpoint):
    if args.flip_weights is None:
        return model if args.flip_tta else None
    mirror, other = load_model(args, args.flip_weights)
    if args.command == "evaluate" and not set(checkpoint["val_names"]).issubset(other["val_names"]):
        raise ValueError("The mirror model must hold out all images used for joint validation")
    return mirror


def inference_loader(args, image_size, val_names=None):
    data = open_dataset(args.data, image_size, labeled=val_names is not None)
    if val_names is not None:
        by_name = {name: i for i, name in enumerate(data.names)}
        missing = set(val_names) - by_name.keys()
        if missing:
            raise ValueError(f"validation images missing from {args.data}: {sorted(missing)[:5]}")
        data = Subset(data, [by_name[name] for name in val_names])
    return make_loader(data, args)


def evaluate(args):
    model, checkpoint = load_model(args)
    loader = inference_loader(args, checkpoint["image_size"], checkpoint["val_names"])
    mirror = load_mirror_model(args, model, checkpoint)
    metrics = validate(
        model, loader, args.device, checkpoint["conf"], checkpoint["iou"], mirror,
    )
    for cls, row in metrics.get('per_class', {}).items():
        print(CLASS_NAMES[cls], json.dumps(row))
    print(f"val={len(loader.dataset)} mAP50={metrics['map50']:.4f} mAP50-95={metrics['map50_95']:.4f}")
    if args.report:
        with atomic_output(args.report) as path:
            Path(path).write_text(json.dumps({
                "weights": str(args.weights), "epoch": checkpoint["epoch"], "images": len(loader.dataset),
                "image_size": checkpoint["image_size"], "flip_tta": mirror is not None,
                "mirror_weights": str(args.flip_weights) if args.flip_weights else None,
                "conf": checkpoint["conf"], "nms_iou": checkpoint["iou"],
                "class_names": list(CLASS_NAMES), **metrics,
            }, indent=2), encoding="utf-8")


@torch.inference_mode()
def predict(args):
    model, checkpoint = load_model(args)
    loader = inference_loader(args, checkpoint["image_size"])
    mirror = load_mirror_model(args, model, checkpoint)
    destination = args.output_dir / "results.zip"
    files_written = 0
    with atomic_output(destination) as path:
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for rows, _, meta in infer_dataset(model, loader, args.device, args.conf, args.iou, mirror):
                lines = [
                    f"{int(cls)} {cx:.9g} {cy:.9g} {w:.9g} {h:.9g} {score:.9g}\n"
                    for cls, cx, cy, w, h, score in rows.tolist()
                ]
                archive.writestr(f"{meta['name']}.txt", "".join(lines))
                files_written += 1
            if files_written != len(loader.dataset):
                raise RuntimeError(f"expected {len(loader.dataset)} prediction files, got {files_written}")
    print(f"{destination} ({files_written} TXT files)")


def get_args():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name, func in (("train", train), ("evaluate", evaluate), ("predict", predict)):
        cmd = subparsers.add_parser(name)
        cmd.set_defaults(func=func)
        split = "Test1000" if name == "predict" else "Train2000"
        cmd.add_argument("--data", type=Path, default=Path("data") / split,
                         help="dataset split directory containing visible, infrared and depth")
        cmd.add_argument("--batch-size", type=int, default=8)
        cmd.add_argument("--workers", type=int, default=0)
        cmd.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
        if name == "train":
            cmd.add_argument("--recipe", choices=("baseline", "quality-balanced"), default="quality-balanced",
                             help="use the original objective or add rare-class sampling and quality targets")
            cmd.add_argument("--fold-data",type=Path,help="Directory containing grouped-fold val.json")
            cmd.add_argument("--epochs", type=int, default=80)
            cmd.add_argument("--image-size", type=int, default=640)
            cmd.add_argument("--lr", type=float, default=0.001)
            cmd.add_argument("--seed", type=int, default=42)
            cmd.add_argument("--val-fraction", type=float, default=0.2)
            cmd.add_argument("--run-dir", type=Path, help="checkpoint directory for this training run")
        else:
            cmd.add_argument("--flip-tta", action="store_true",
                             help="fuse predictions from the original image and its horizontal flip")
            cmd.add_argument("--flip-weights", type=Path,
                             help="use a second local checkpoint for the mirrored forward pass")
            cmd.add_argument("--weights", type=Path, default=Path("runs/quality-balanced/best.pt"))
        if name == "predict":
            cmd.add_argument("--output-dir", type=Path, default=Path("submission"))
        if name == "evaluate":
            cmd.add_argument("--report", type=Path, help="save overall and per-class validation metrics as JSON")
        if name != "evaluate":
            cmd.add_argument("--conf", type=float, default=0.01, help="minimum detection score")
            cmd.add_argument("--iou", type=float, default=0.6, help="class-wise NMS IoU threshold")
    args = parser.parse_args()
    if args.command == "train" and args.run_dir is None:
        args.run_dir = Path("runs") / ("detector" if args.recipe == "baseline" else args.recipe)
    if args.workers < 0 or args.batch_size < 1:
        parser.error("--workers must be nonnegative and --batch-size must be positive")
    if hasattr(args, "conf") and not (0 <= args.conf <= 1 and 0 <= args.iou <= 1):
        parser.error("--conf and --iou must lie in [0,1]")
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    args.device = torch.device(args.device)
    return args


if __name__ == "__main__":
    options = get_args()
    options.func(options)
