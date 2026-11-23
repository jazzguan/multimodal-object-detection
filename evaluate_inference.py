"""Compare validation mAP for inference settings using only Train2000 labels."""

import argparse
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "baseline"))
os.environ["MMD_LABEL_DIR"] = "labels_clean"
os.environ["YOLO_AUTOINSTALL"] = "False"

from ultralytics import YOLO  # noqa: E402


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--device", default="cpu")
    p.add_argument("--augment", action="store_true")
    args = p.parse_args()
    metrics = YOLO(args.weights).val(
        data=str(ROOT / "work" / "splits" / "data.yaml"),
        split="val",
        imgsz=args.imgsz,
        batch=1,
        workers=0,
        device=args.device,
        augment=args.augment,
        plots=False,
        verbose=False,
    )
    print("mAP50-95:", metrics.box.map)
    print("class APs:", list(zip(metrics.names.values(), metrics.box.maps)))
