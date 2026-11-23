"""TTA probe: replace one member's val predictions with augment=True (TTA) preds."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from ultralytics import YOLO

import ensemble
from auto_pipeline import BASE_MEMBERS, scaled, evaluate
from competition import WORK

CACHE = WORK / "ensemble_cache"


def tta_predictions(weights: Path, split: str, imgsz: int, device: str = "0"):
    identity = f"TTA:{weights.resolve()}:{weights.stat().st_size}:{weights.stat().st_mtime_ns}:{split}:{imgsz}"
    key = hashlib.sha256(identity.encode()).hexdigest()[:16]
    cache = CACHE / f"tta-{key}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    paths = ensemble.files(split)
    model = YOLO(str(weights))
    data = {}
    for i, result in enumerate(model.predict(source=[str(p) for p in paths], stream=True, imgsz=imgsz, batch=1,
                                                device=device, conf=0.001, iou=0.65, max_det=100,
                                                augment=True, verbose=False), 1):
        boxes = result.boxes
        data[Path(result.path).stem] = [] if boxes is None or not len(boxes) else [
            [int(c), *[float(x) for x in np.clip(xyxy, 0, 1)], float(p)]
            for c, xyxy, p in zip(boxes.cls.cpu().numpy().astype(int), boxes.xyxyn.cpu().numpy(), boxes.conf.cpu().numpy())
        ]
        if i % 100 == 0:
            print(f"TTA {weights.name}: {i}/{len(paths)}", flush=True)
    cache.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    return data


base = {}
for tag, path, imgsz, weight, fr in BASE_MEMBERS:
    base[tag] = (scaled(ensemble.predictions(path, "val", imgsz, "0", faster_rcnn=fr), weight), imgsz)
truth = ensemble.labels()
print(f"base @0.75 {evaluate(list(base.values()), truth, 0.75)[0]:.5f}", flush=True)

target = "26m960"
path = [m for m in BASE_MEMBERS if m[0] == target][0][1]
tta = scaled(tta_predictions(path, "val", 960), 1.0)
items = [(tta, 960) if k == target else v for k, v in base.items()]
print(f"26m960 TTA swap @0.75: {evaluate(items, truth, 0.75)[0]:.5f}", flush=True)
