"""Sweep fusion IoU and P2 weight on cached val predictions (4 models)."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ensemble
from competition import WORK

CACHE = WORK / "ensemble_cache"
KEYS = {
    "yolo11s": "85792ea051008b34",
    "yolo26s": "a58534ca4805a6bb",
    "frcnn": "c0459a83101a584a",
    "p2": "799d67cf8bd05ae4",
}


def load(key: str) -> dict[str, list[list[float]]]:
    return json.loads((CACHE / f"{key}.json").read_text(encoding="utf-8"))


def scaled(pred, weight: float):
    if weight == 1.0:
        return pred
    return {n: [[*r[:5], r[5] * weight] for r in rows] for n, rows in pred.items()}


truth = ensemble.labels()
base = {k: load(v) for k, v in KEYS.items()}

for label, models in {
    "3model": [base["yolo11s"], base["yolo26s"], base["frcnn"]],
    "4model": [base["yolo11s"], base["yolo26s"], base["frcnn"]],
}.items():
    if label == "4model":
        for w in (0.5, 0.7, 1.0):
            variant = models + [scaled(base["p2"], w)]
            for iou in (0.6, 0.65, 0.7, 0.75, 0.8):
                ap, _ = ensemble.average_precision(ensemble.fuse(variant, iou), truth)
                print(f"4model w={w} iou={iou} -> {ap:.5f}", flush=True)
    else:
        for iou in (0.65, 0.7, 0.75, 0.8):
            ap, _ = ensemble.average_precision(ensemble.fuse(models, iou), truth)
            print(f"3model iou={iou} -> {ap:.5f}", flush=True)
