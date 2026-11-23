"""Load every checkpoint and run one real image through it, so a cache hit cannot hide a broken weight.

Run: D:\\NN\\.venv\\Scripts\\python.exe work/handover_model_test.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "baseline"))
os.environ["MMD_LABEL_DIR"] = "labels_clean"
os.environ["YOLO_AUTOINSTALL"] = "False"

import numpy as np  # noqa: E402
import torch  # noqa: E402

from competition import WORK  # noqa: E402
from ultralytics import YOLO  # noqa: E402

YOLO_RUNS = {
    "yolo11s": (WORK / "runs" / "rgbdt-s-960-v1" / "weights" / "best.pt", 960),
    "yolo26s": (WORK / "runs" / "rgbdt-yolo26s-960-v1" / "weights" / "best.pt", 960),
    "yolo12s": (WORK / "runs" / "rgbdt-yolo12s-768-pilot" / "weights" / "best.pt", 768),
    "yolov8s_p2": (WORK / "runs" / "rgbdt-yolov8s-p2-768-pilot" / "weights" / "best.pt", 768),
}
RCNN = WORK / "runs" / "rgbdt-faster-rcnn-768-pilot" / "weights" / "best.pt"

val_image = Path((WORK / "splits" / "val.txt").read_text(encoding="utf-8").splitlines()[0])
results: dict = {}

for name, (weights, imgsz) in YOLO_RUNS.items():
    t0 = time.time()
    model = YOLO(str(weights))
    out = model.predict(source=[str(val_image)], imgsz=imgsz, device=0, conf=0.001, iou=0.65,
                        max_det=100, verbose=False)[0]
    boxes = out.boxes
    results[name] = {
        "imgsz": imgsz,
        "boxes": 0 if boxes is None else int(len(boxes)),
        "classes": sorted({int(c) for c in boxes.cls.cpu().numpy()}) if boxes is not None and len(boxes) else [],
        "top_conf": round(float(boxes.conf.max()), 4) if boxes is not None and len(boxes) else None,
        "seconds": round(time.time() - t0, 2),
    }
    del model
torch.cuda.empty_cache()

# Faster R-CNN: rebuild the 7-channel architecture and load the saved state dict.
from train_faster_rcnn import ContestDataset, collate, create_model, predict  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

t0 = time.time()
checkpoint = torch.load(RCNN, map_location="cpu", weights_only=True)
saved_imgsz = int(checkpoint.get("imgsz", 768))
model = create_model(saved_imgsz, pretrained=False)
missing, unexpected = model.load_state_dict(checkpoint["model"], strict=True)
device = torch.device("cuda:0")
model.to(device)
loader = DataLoader(ContestDataset("val", saved_imgsz), batch_size=1, collate_fn=collate)
for names, images, _ in loader:
    preds = predict(model, [(names, images, _)], device, True)
    break
results["faster_rcnn"] = {
    "imgsz": saved_imgsz,
    "trained_epoch": checkpoint.get("epoch"),
    "boxes": len(next(iter(preds.values()))) if preds else 0,
    "missing_keys": len(missing),
    "unexpected_keys": len(unexpected),
    "seconds": round(time.time() - t0, 2),
}

print(json.dumps(results, indent=2, ensure_ascii=False))
