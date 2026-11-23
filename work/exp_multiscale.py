"""Val-side experiments: multi-scale members and fusion weight sweep.

All numbers use the same protocol as the submitted pipeline (conf 0.001,
NMS 0.65, normalised xyxy, 101-point AP) so results are comparable with the
existing 0.48004 / 0.48861 references.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ensemble
from competition import WORK

CACHE = WORK / "ensemble_cache"
W = {
    "y11s": WORK / "runs/rgbdt-s-960-v1/weights/best.pt",
    "y26s": WORK / "runs/rgbdt-yolo26s-960-v1/weights/best.pt",
    "fr": WORK / "runs/rgbdt-faster-rcnn-768-pilot/weights/best.pt",
    "p2": WORK / "checkpoints/cloud-p2-960-v1-best84.pt",
}


def pred(name: str, size: int):
    return ensemble.predictions(W[name], "val", size, "0", faster_rcnn=(name == "fr"))


def scaled(preds, weight):
    if weight == 1.0:
        return preds
    return {n: [[*r[:5], r[5] * weight] for r in rows] for n, rows in preds.items()}


truth = ensemble.labels()

members = {
    "y11s@960": pred("y11s", 960),
    "y11s@1152": pred("y11s", 1152),
    "y26s@960": pred("y26s", 960),
    "y26s@1152": pred("y26s", 1152),
}
for key, p in members.items():
    ap, cls = ensemble.average_precision(p, truth)
    print(f"single {key} -> {ap:.5f}  bicycle={cls[5]:.3f} light={cls[8]:.3f}", flush=True)

combos = {
    "base4": [(members["y11s@960"], 1.0), (members["y26s@960"], 1.0), (pred("fr", 768), 1.0), (pred("p2", 960), 0.7)],
    "base4+1152(y11s)": [(members["y11s@960"], 0.9), (members["y11s@1152"], 0.9), (members["y26s@960"], 1.0), (pred("fr", 768), 1.0), (pred("p2", 960), 0.7)],
    "base4+1152(both)": [(members["y11s@960"], 0.9), (members["y11s@1152"], 0.9), (members["y26s@960"], 0.9), (members["y26s@1152"], 0.9), (pred("fr", 768), 1.0), (pred("p2", 960), 0.7)],
}

for name, items in combos.items():
    models = [scaled(p, w) for p, w in items]
    for iou in (0.65, 0.70):
        ap, cls = ensemble.average_precision(ensemble.fuse(models, iou), truth)
        print(f"{name} iou={iou} -> {ap:.5f}  bicycle={cls[5]:.3f} light={cls[8]:.3f} person={cls[0]:.3f}", flush=True)
