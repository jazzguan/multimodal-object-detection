"""Fine-tune the mid-fusion detector (RGB trunk + IR/depth branch gated at P3/P4).

Same training recipe as train_local.py so the comparison is apples-to-apples:
same data split, same augmentation, same optimizer/lr schedule.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from competition import BASELINE, WEIGHTS_DIR

sys.path.insert(0, str(BASELINE))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ["YOLO_AUTOINSTALL"] = "False"

from ultralytics.models.yolo.detect import DetectionTrainer  # noqa: E402

from midfusion import build_midfusion  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--init", type=Path, required=True)
    parser.add_argument("--cfg", default="yolo26m.yaml")
    parser.add_argument("--name", required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="0")
    parser.add_argument("--cache", choices=["none", "ram", "disk"], default="none")
    parser.add_argument("--data-yaml", type=Path)
    parser.add_argument("--lr0", type=float, default=3e-4)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--close-mosaic", type=int, default=5)
    parser.add_argument("--mosaic", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=456)
    args = parser.parse_args()

    data_yaml = args.data_yaml.resolve(strict=True)
    args.init = args.init.resolve(strict=True)
    run_dir = WEIGHTS_DIR / args.name
    if run_dir.exists():
        raise FileExistsError(run_dir)

    model = build_midfusion(cfg=args.cfg, nc=12, init=args.init)
    print(f"mid-fusion from {args.init} imgsz={args.imgsz} batch={args.batch}", flush=True)

    # This ultralytics build does not accept a module instance in YOLO(); drive the trainer directly.
    trainer = DetectionTrainer(
        overrides=dict(
            model=args.cfg,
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
    )
    trainer.model = model
    trainer.train()


if __name__ == "__main__":
    main()
