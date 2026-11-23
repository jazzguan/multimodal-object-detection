"""Train and submit one RGB/thermal/depth detector for the AI Studio contest.

Only Train2000 labels are used for fitting or validation. Test1000 is read in
``predict`` mode after training. Run with D:/NN/.venv/Scripts/python.exe.
"""

from __future__ import annotations

import argparse
import math
import os
import random
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent
BASELINE = ROOT / "baseline"
sys.path.insert(0, str(BASELINE))
os.environ["MMD_LABEL_DIR"] = "labels_clean"
os.environ["YOLO_AUTOINSTALL"] = "False"

NAMES = ["person", "boat", "animal", "seat", "sign", "bicycle", "car", "ball", "light", "garbage can", "uav", "tricycle"]
WORK = ROOT / "work"
TRAIN_ROOT = WORK / "Train2000" if (WORK / "Train2000" / "visible").is_dir() else ROOT / "data" / "Train2000"
TEST_ROOT = WORK / "Test1000" if (WORK / "Test1000" / "visible").is_dir() else ROOT / "data" / "Test1000"
MODEL_YAML = BASELINE / "ultralytics" / "cfg" / "models" / "multimodal" / "rgbdt-fusion-yolo11.yaml"
WEIGHTS_DIR = WORK / "runs"


def images(split: Path) -> list[Path]:
    return sorted(p for p in (split / "visible").iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})


def checked_pairs(split: Path) -> list[Path]:
    paths = images(split)
    for path in paths:
        for modality in ("infrared", "depth"):
            paired = split / modality / path.name
            if not paired.is_file():
                raise FileNotFoundError(paired)
        if split == TRAIN_ROOT and not (split / "labels" / f"{path.stem}.txt").is_file():
            raise FileNotFoundError(split / "labels" / f"{path.stem}.txt")
    return paths


def clean_labels(paths: list[Path]) -> dict[str, Counter]:
    target = TRAIN_ROOT / "labels_clean"
    target.mkdir(exist_ok=True)
    stats: Counter = Counter()
    per_image: dict[str, Counter] = {}
    for path in paths:
        source = TRAIN_ROOT / "labels" / f"{path.stem}.txt"
        rows: list[tuple[int, float, float, float, float]] = []
        seen: set[tuple[int, int, int, int, int]] = set()
        cls_counts: Counter = Counter()
        for line in source.read_text(encoding="utf-8").splitlines():
            fields = line.split()
            if len(fields) != 5:
                stats["bad_length"] += 1
                continue
            try:
                cls = int(fields[0])
                x, y, w, h = map(float, fields[1:])
            except ValueError:
                stats["bad_number"] += 1
                continue
            if cls not in range(len(NAMES)) or not all(map(math.isfinite, (x, y, w, h))) or w <= 0 or h <= 0:
                stats["invalid"] += 1
                continue
            x1, y1 = max(0.0, x - w / 2), max(0.0, y - h / 2)
            x2, y2 = min(1.0, x + w / 2), min(1.0, y + h / 2)
            if x2 - x1 < 1e-4 or y2 - y1 < 1e-4:
                stats["outside"] += 1
                continue
            fixed = (cls, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)
            key = (cls, *(round(v * 100000) for v in fixed[1:]))
            if key in seen:
                stats["duplicate"] += 1
                continue
            seen.add(key)
            rows.append(fixed)
            cls_counts[cls] += 1
            if abs(fixed[1] - x) + abs(fixed[2] - y) + abs(fixed[3] - w) + abs(fixed[4] - h) > 1e-8:
                stats["clipped"] += 1
        out = target / f"{path.stem}.txt"
        out.write_text("".join(f"{c} {x:.8f} {y:.8f} {w:.8f} {h:.8f}\n" for c, x, y, w, h in rows), encoding="utf-8")
        per_image[path.stem] = cls_counts
        stats["kept"] += len(rows)
    print("Label cleaning:", dict(stats), flush=True)
    return per_image


def prepare(*, include_test: bool = True) -> Path:
    train_paths = checked_pairs(TRAIN_ROOT)
    if len(train_paths) != 2000:
        raise ValueError(f"Expected 2000 training samples, got {len(train_paths)}")
    if include_test:
        test_paths = checked_pairs(TEST_ROOT)
        if len(test_paths) != 1000:
            raise ValueError(f"Expected 1000 test samples, got {len(test_paths)}")
    classes = clean_labels(train_paths)
    # Find a deterministic split that retains every rare class in validation.
    n_val = 400
    best = None
    total = Counter()
    for counts in classes.values():
        total.update(counts)
    for seed in range(500):
        shuffled = train_paths.copy()
        random.Random(seed).shuffle(shuffled)
        val = shuffled[:n_val]
        counts = Counter()
        for p in val:
            counts.update(classes[p.stem])
        if any(counts[c] == 0 for c in range(len(NAMES))):
            continue
        score = sum(abs(counts[c] / total[c] - 0.20) for c in range(len(NAMES)))
        if best is None or score < best[0]:
            best = (score, seed, shuffled, counts)
    if best is None:
        raise RuntimeError("Could not construct a validation split containing every class")
    _, seed, shuffled, val_counts = best
    print("Split seed:", seed, "validation class boxes:", dict(val_counts), flush=True)
    WORK.mkdir(exist_ok=True)
    split_dir = WORK / "splits"
    split_dir.mkdir(exist_ok=True)
    train_subset = shuffled[n_val:]
    repeated_train = []
    for path in train_subset:
        present = classes[path.stem]
        repeat = 4 if 11 in present else 2 if 1 in present or 7 in present else 1
        repeated_train.extend([path] * repeat)
    print(f"Rare-class sampling: {len(train_subset)} unique train images, {len(repeated_train)} train entries", flush=True)
    for name, subset in (("train", repeated_train), ("val", shuffled[:n_val])):
        (split_dir / f"{name}.txt").write_text("\n".join(p.as_posix() for p in subset) + "\n", encoding="utf-8")
    config = {
        "path": ROOT.as_posix(),
        "train": (split_dir / "train.txt").as_posix(),
        "val": (split_dir / "val.txt").as_posix(),
        "channels": 7,
        "names": {i: n for i, n in enumerate(NAMES)},
    }
    if include_test:
        config["test"] = (TEST_ROOT / "visible").as_posix()
    target = split_dir / "data.yaml"
    target.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return target


def train(args: argparse.Namespace) -> None:
    import torch
    from ultralytics import YOLO

    data_yaml = prepare()
    run_dir = WEIGHTS_DIR / args.name
    if run_dir.exists():
        raise FileExistsError(f"Run already exists: {run_dir}. Choose another --name or use resume.")
    model_config = WORK / f"rgbdt-fusion-yolo11{args.scale}.yaml"
    arch = yaml.safe_load(MODEL_YAML.read_text(encoding="utf-8"))
    arch["scale"] = args.scale
    model_config.write_text(yaml.safe_dump(arch, sort_keys=False), encoding="utf-8")
    pretrained_path = f"yolo11{args.scale}.pt"
    pretrained = YOLO(pretrained_path)
    model = YOLO(str(model_config))
    model.load(pretrained_path)
    first = pretrained.model.model[0]
    fusion = model.model.model[0]
    with torch.no_grad():
        fusion.conv_rgb.load_state_dict(first.state_dict())
        fusion.conv_ir.load_state_dict(first.state_dict())
        depth_state = first.state_dict()
        depth_state["conv.weight"] = depth_state["conv.weight"].mean(1, keepdim=True)
        fusion.conv_depth.load_state_dict(depth_state)
    print("Loaded COCO pretrained backbone and initialized three sensor stems", flush=True)
    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        fraction=args.fraction,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        project=str(WEIGHTS_DIR),
        name=args.name,
        exist_ok=False,
        amp=True,
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        cos_lr=True,
        plots=False,
        cache=args.cache if args.cache != "none" else False,
        deterministic=True,
        seed=args.seed,
        patience=args.patience,
        close_mosaic=min(10, max(args.epochs // 5, 1)),
        mosaic=0.5,
        mixup=0.0,
        degrees=0.0,
        translate=0.05,
        scale=0.2,
        fliplr=0.5,
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.0,
    )


def predict(args: argparse.Namespace) -> None:
    from ultralytics import YOLO

    paths = checked_pairs(TEST_ROOT)
    weights = WEIGHTS_DIR / args.name / "weights" / "best.pt"
    if not weights.is_file():
        raise FileNotFoundError(weights)
    out_dir = WORK / "predictions" / args.name
    if out_dir.exists():
        raise FileExistsError(out_dir)
    out_dir.mkdir(parents=True)
    model = YOLO(str(weights))
    results = model.predict(
        source=[str(p) for p in paths],
        stream=True,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        conf=0.001,
        iou=0.65,
        max_det=100,
        verbose=False,
    )
    n = 0
    for result in results:
        name = Path(result.path).stem
        boxes = result.boxes
        rows = []
        if boxes is not None and len(boxes):
            xyxy = boxes.xyxyn.cpu().numpy()
            conf = boxes.conf.cpu().numpy()
            cls = boxes.cls.cpu().numpy().astype(int)
            order = np.argsort(-conf)[:100]
            for i in order:
                x1, y1, x2, y2 = np.clip(xyxy[i], 0, 1)
                x, y, w, h = (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1
                if 0 <= cls[i] < len(NAMES) and w > 0 and h > 0 and math.isfinite(float(conf[i])):
                    rows.append(f"{cls[i]} {x:.8f} {y:.8f} {w:.8f} {h:.8f} {conf[i]:.8f}\n")
        (out_dir / f"{name}.txt").write_text("".join(rows), encoding="utf-8")
        n += 1
        if n % 100 == 0:
            print(f"Predicted {n}/{len(paths)}", flush=True)
    expected = {p.stem for p in paths}
    actual = {p.stem for p in out_dir.glob("*.txt")}
    if actual != expected:
        raise RuntimeError(f"Missing/extra predictions: {len(expected - actual)}/{len(actual - expected)}")
    archive = WORK / "results.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for file in sorted(out_dir.glob("*.txt")):
            z.write(file, file.name)
    verify_archive(archive, expected)
    print(f"Wrote {archive} with {len(actual)} prediction files", flush=True)


def resume(args: argparse.Namespace) -> None:
    from ultralytics import YOLO

    checkpoint = WEIGHTS_DIR / args.name / "weights" / "last.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    YOLO(str(checkpoint)).train(resume=True, device=args.device, workers=args.workers)


def verify_archive(archive: Path, expected: set[str] | None = None) -> None:
    if expected is None:
        expected = {p.stem for p in checked_pairs(TEST_ROOT)}
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        if len(names) != len(expected) or {Path(n).stem for n in names} != expected:
            raise ValueError("The archive does not contain one TXT per test image")
        for name in names:
            if "/" in name or "\\" in name or not name.endswith(".txt"):
                raise ValueError(f"Unexpected archive member: {name}")
            lines = z.read(name).decode("utf-8").splitlines()
            if len(lines) > 100:
                raise ValueError(f"More than 100 boxes in {name}")
            for line in lines:
                fields = line.split()
                if len(fields) != 6:
                    raise ValueError(f"Malformed result in {name}: {line}")
                cls = int(fields[0])
                coords = [float(v) for v in fields[1:]]
                if cls not in range(len(NAMES)) or not all(math.isfinite(v) and 0 <= v <= 1 for v in coords):
                    raise ValueError(f"Out-of-range result in {name}: {line}")
    print("Submission archive passed structural checks", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["prepare", "train", "resume", "predict", "check-zip"])
    p.add_argument("--name", default="rgbdt-n-960")
    p.add_argument("--scale", choices=["n", "s", "m"], default="n")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--fraction", type=float, default=1.0)
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--batch", type=int, default=3)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--cache", choices=["none", "ram", "disk"], default="ram")
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="0")
    args = p.parse_args()
    if args.command == "prepare":
        prepare()
    elif args.command == "train":
        train(args)
    elif args.command == "resume":
        resume(args)
    elif args.command == "check-zip":
        verify_archive(WORK / "results.zip")
    else:
        predict(args)


if __name__ == "__main__":
    main()
