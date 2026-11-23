"""Swap-eval: replace the 26m@960 member with the new cloud 26m@1152 checkpoint."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ensemble
from auto_pipeline import BASE_MEMBERS, scaled, evaluate

NEW = Path(r"D:\NN\work\checkpoints\cloud-26m-1152-cont39-ep34-best.pt")

new_pred = ensemble.predictions(NEW, "val", 1152, "0")
base_cache = {}
for tag, path, imgsz, weight, fr in BASE_MEMBERS:
    base_cache[tag] = (scaled(ensemble.predictions(path, "val", imgsz, "0", faster_rcnn=fr), weight), imgsz)

truth = ensemble.labels()


def build(kind: str, new_weight: float = 1.0):
    items = []
    for tag, path, imgsz, weight, fr in BASE_MEMBERS:
        if kind == "swap" and tag == "26m960":
            items.append((scaled(new_pred, new_weight), 1152))
            continue
        items.append(base_cache[tag])
    if kind == "add":
        items.append((scaled(new_pred, new_weight), 1152))
    return items


for kind in ("swap", "add"):
    for iou in (0.72, 0.75, 0.78):
        ap, _ = evaluate(build(kind), truth, iou)
        print(f"{kind} iou{iou}: {ap:.5f}", flush=True)

for w in (0.9, 1.1):
    ap, _ = evaluate(build("swap", w), truth, 0.75)
    print(f"swap w{w} iou0.75: {ap:.5f}", flush=True)
