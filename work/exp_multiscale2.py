"""Second sweep: multi-scale members plus a 1152 P2 member."""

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
    "p2_1152": get("p2", 1152),
}
for key in ("p2_1152",):
    ap, cls = ensemble.average_precision(c[key], truth)
    print(f"single {key} -> {ap:.5f}", flush=True)

six = [
    (c["y11s960"], 1.0),
    (c["y11s1152"], 0.9),
    (c["y26s960"], 1.0),
    (c["y26s1152"], 0.9),
    (c["fr768"], 1.0),
    (c["p2_960"], 0.7),
]
variants = {
    "six(0.9@1152)": six,
    "six(1.0@1152)": [
        (c["y11s960"], 1.0), (c["y11s1152"], 1.0),
        (c["y26s960"], 1.0), (c["y26s1152"], 1.0),
        (c["fr768"], 1.0), (c["p2_960"], 0.7),
    ],
    "seven(+p2_1152@0.6)": six + [(c["p2_1152"], 0.6)],
    "seven(+p2_1152@0.8)": six + [(c["p2_1152"], 0.8)],
    "swap(p2_1152 instead)": [
        (c["y11s960"], 1.0), (c["y11s1152"], 0.9),
        (c["y26s960"], 1.0), (c["y26s1152"], 0.9),
        (c["fr768"], 1.0), (c["p2_1152"], 0.7),
    ],
}

for name, items in variants.items():
    models = [scaled(p, w) for p, w in items]
    row = []
    for iou in (0.60, 0.65, 0.70, 0.75):
        ap, _ = ensemble.average_precision(ensemble.fuse(models, iou), truth)
        row.append(f"{iou}:{ap:.5f}")
    print(f"{name} -> " + "  ".join(row), flush=True)
