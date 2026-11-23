"""Local-GPU fine-tune of the seven-channel multimodal detector.

Difference from train_yolo26.py: it can start from one of our own trained
checkpoints (--init), which avoids downloading pretrained weights and lets us
do a resolution upscale fine-tune on the 8 GB laptop GPU.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from competition import BASELINE, WORK, WEIGHTS_DIR

sys.path.insert(0, str(BASELINE))
os.environ["YOLO_AUTOINSTALL"] = "False"

from ultralytics import YOLO  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--init", type=Path, required=True, help="local .pt checkpoint to fine-tune")
    parser.add_argument("--name", required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--imgsz", type=int, default=1152)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="0")
    parser.add_argument("--cache", choices=["none", "ram", "disk"], default="none")
    parser.add_argument("--data-yaml", type=Path)
    parser.add_argument("--lr0", type=float, default=5e-4)
    parser.add_argument("--warmup-epochs", type=float, default=3.0)
    parser.add_argument("--warmup-bias-lr", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--close-mosaic", type=int, default=8)
    parser.add_argument("--mosaic", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=456)
    args = parser.parse_args()

    args.init = args.init.resolve(strict=True)
    data_yaml = args.data_yaml.resolve(strict=True)
    run_dir = WEIGHTS_DIR / args.name
    if run_dir.exists():
        raise FileExistsError(run_dir)

    model = YOLO(str(args.init))
    print(f"Fine-tuning from {args.init} at imgsz={args.imgsz} batch={args.batch}", flush=True)

    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        project=str(WEIGHTS_DIR),
        name=args.name,
        exist_ok=False,
        amp=True,
        optimizer="AdamW",
        lr0=args.lr0,
        warmup_epochs=args.warmup_epochs,
        warmup_bias_lr=args.warmup_bias_lr,
        lrf=0.01,
        cos_lr=True,
        plots=False,
        cache=args.cache if args.cache != "none" else False,
        deterministic=True,
        seed=args.seed,
        patience=args.patience,
        close_mosaic=args.close_mosaic,
        mosaic=args.mosaic,
        mixup=0.0,
        degrees=0.0,
        translate=0.05,
        scale=0.15,
        fliplr=0.5,
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.0,
    )


if __name__ == "__main__":
    main()
