"""Add the freshly trained yolo26m member and measure fusion gain."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ensemble
from competition import WORK

W = {
    "y11s": WORK / "runs/rgbdt-s-960-v1/weights/best.pt",
    "y26s": WORK / "runs/rgbdt-yolo26s-960-v1/weights/best.pt",
    "fr": WORK / "runs/rgbdt-faster-rcnn-768-pilot/weights/best.pt",
    "p2": WORK / "checkpoints/cloud-p2-960-v1-best84.pt",
    "26m": WORK / "checkpoints/cloud-yolo26m-960-v1-best.pt",
}


def get(name: str, size: int):
    return ensemble.predictions(W[name], "val", size, "0", faster_rcnn=(name == "fr"))


def scaled(preds, weight):
    if weight == 1.0:
        return preds
    return {n: [[*r[:5], r[5] * weight] for r in rows] for n, rows in preds.items()}


truth = ensemble.labels()
c = {
    "y11s960": get("y11s", 960),
    "y11s1152": get("y11s", 1152),
    "y26s960": get("y26s", 960),
    "y26s1152": get("y26s", 1152),
    "fr768": get("fr", 768),
    "p2_960": get("p2", 960),
    "26m960": get("26m", 960),
}

ap, cls = ensemble.average_precision(c["26m960"], truth)
print(f"single 26m@960 -> {ap:.5f}  person={cls[0]:.3f} bicycle={cls[5]:.3f} light={cls[8]:.3f}", flush=True)

six = [
    (c["y11s960"], 1.0), (c["y11s1152"], 1.0),
    (c["y26s960"], 1.0), (c["y26s1152"], 1.0),
    (c["fr768"], 1.0), (c["p2_960"], 0.7),
]

variants = {
    "six": six,
    "seven(+26m@1.0)": six + [(c["26m960"], 1.0)],
    "seven(+26m@0.7)": six + [(c["26m960"], 0.7)],
    "six_swap26m(for y26s960)": [
        (c["y11s960"], 1.0), (c["y11s1152"], 1.0),
        (c["26m960"], 1.0), (c["y26s960"], 0.8),
        (c["y26s1152"], 1.0), (c["fr768"], 1.0), (c["p2_960"], 0.7),
    ],
}

for name, items in variants.items():
    models = [scaled(p, w) for p, w in items]
    row = []
    for iou in (0.65, 0.70, 0.75):
        v, _ = ensemble.average_precision(ensemble.fuse(models, iou), truth)
        row.append(f"{iou}:{v:.5f}")
    print(f"{name} -> " + "  ".join(row), flush=True)
