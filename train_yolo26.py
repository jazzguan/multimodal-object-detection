"""Train seven-channel YOLO26, YOLO12, or YOLOv8-P2 on official contest data."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch
import yaml

from competition import BASELINE, NAMES, WORK, WEIGHTS_DIR, prepare

sys.path.insert(0, str(BASELINE))
os.environ["YOLO_AUTOINSTALL"] = "False"

from ultralytics import YOLO  # noqa: E402

ARCHITECTURES = {
    "yolo26": ("26/yolo26.yaml", "yolo26", ""),
    "yolo12": ("12/yolo12.yaml", "yolo12", ""),
    "yolov8-p2": ("v8/yolov8-p2.yaml", "yolov8", "-p2"),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--architecture", choices=ARCHITECTURES, default="yolo26")
    parser.add_argument("--name")
    parser.add_argument("--scale", choices=["n", "s", "m"], default="s")
    parser.add_argument("--epochs", type=int, default=90)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--fraction", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--device", default="0")
    parser.add_argument("--cache", choices=["none", "ram", "disk"], default="ram")
    parser.add_argument("--data-yaml", type=Path, help="Reuse a prepared split from competition.py")
    parser.add_argument("--gpu-memory-fraction", type=float, help="Cap PyTorch CUDA allocations for concurrent runs")
    args = parser.parse_args()

    if args.gpu_memory_fraction is not None:
        if not 0 < args.gpu_memory_fraction <= 1 or not args.device.isdecimal():
            parser.error("--gpu-memory-fraction requires a value in (0, 1] and a single GPU index")
        torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction, int(args.device))

    relative_yaml, family, suffix = ARCHITECTURES[args.architecture]
    model_id = f"{family}{args.scale}{suffix}"
    args.name = args.name or f"rgbdt-{model_id}-{args.imgsz}-v1"
    data_yaml = args.data_yaml.resolve(strict=True) if args.data_yaml else prepare(include_test=False)
    run_dir = WEIGHTS_DIR / args.name
    if run_dir.exists():
        raise FileExistsError(run_dir)

    source_yaml = BASELINE / "ultralytics" / "cfg" / "models" / relative_yaml
    config = yaml.safe_load(source_yaml.read_text(encoding="utf-8"))
    config["nc"] = len(NAMES)
    config["ch"] = 7
    config["scale"] = args.scale
    config_path = WORK / f"rgbdt-{model_id}.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    pretrained_path = f"{family}{args.scale}.pt"
    pretrained = YOLO(pretrained_path)
    model = YOLO(str(config_path))
    if suffix == "-p2":
        # The P2 branch shifts the subsequent neck layers by six indices.
        # Transfer the shared backbone and neck, leaving the new head fresh.
        target_layers = model.model.model
        for source_index, source_layer in enumerate(pretrained.model.model[1:21], start=1):
            target_index = source_index if source_index < 16 else source_index + 6
            target_layers[target_index].load_state_dict(source_layer.state_dict())
        target_layers[0].bn.load_state_dict(pretrained.model.model[0].bn.state_dict())
        model.ckpt = pretrained.ckpt
        model.overrides["pretrained"] = pretrained_path
    else:
        model.load(pretrained_path)
    # The new architecture has a seven-channel early-fusion stem. Preserve
    # the RGB initialization and start auxiliary channels with small weights.
    original = pretrained.model.model[0].conv.weight
    stem = model.model.model[0].conv.weight
    if stem.shape[1] != 7 or original.shape[1] != 3 or stem.shape[0] != original.shape[0]:
        raise ValueError(f"Unexpected stem shapes: {tuple(stem.shape)}, {tuple(original.shape)}")
    with torch.no_grad():
        stem.zero_()
        stem[:, :3].copy_(original)
        stem[:, 3:6].copy_(original * 0.05)
        stem[:, 6:7].copy_(original.mean(dim=1, keepdim=True) * 0.05)
    print(f"Initialized {model_id} early-fusion stem from public pretrained weights", flush=True)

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
        patience=25,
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


if __name__ == "__main__":
    main()
