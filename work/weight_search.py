"""Greedy per-member weight + fusion-NMS search, validated on a held-out half.

Uses cached val predictions only (no GPU). Split val 400 into A/B by name hash,
optimise on A, report gain on B against the flat-weight baseline.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import ensemble
from auto_pipeline import BASE_MEMBERS, scaled, evaluate
from competition import WORK
import json

EXTRA = [
    ("cont39", WORK / "checkpoints/cloud-26m-1152-cont39-ep34-best.pt", 1152, 1.0, False),
    ("l1344", WORK / "runs/local-26m-1344-ft-v1/weights/best.pt", 1344, 1.0, False),
]

def build():
    items = []
    tags = []
    for tag, path, imgsz, weight, fr in BASE_MEMBERS:
        items.append((ensemble.predictions(path, "val", imgsz, "0", faster_rcnn=fr), imgsz))
        tags.append(tag)
    for tag, path, imgsz, w, fr in EXTRA:
        if path.exists():
            items.append((ensemble.predictions(path, "val", imgsz, "0", faster_rcnn=fr), imgsz))
            tags.append(tag)
    return items, tags

def subset(preds, names):
    return {k: v for k, v in preds.items() if k in names}

def ap_of(items, weights, truth, iou, names):
    models = [subset(p, names) for p, _ in items]
    mods = []
    for p, w in zip(models, weights):
        mods.append(scaled(p, w))
    gt = {k: v for k, v in truth.items() if k in names}
    return ensemble.average_precision(ensemble.fuse(mods, iou), gt)[0]

def main():
    items, tags = build()
    truth = ensemble.labels()
    names = sorted(truth)
    A = set(names[0::2])
    B = set(names[1::2])
    print("members:", tags, flush=True)

    w = [1.0] * len(items)
    iou = 0.75
    best_a = ap_of(items, w, truth, iou, A)
    print(f"start A={best_a:.5f} B={ap_of(items, w, truth, iou, B):.5f}", flush=True)

    for rnd in range(2):
        for idx in range(len(items)):
            for cand in (0.6, 0.8, 1.0, 1.2, 1.5):
                if abs(cand - w[idx]) < 1e-9:
                    continue
                tw = list(w)
                tw[idx] = cand
                s = ap_of(items, tw, truth, iou, A)
                if s > best_a + 1e-5:
                    best_a, w = s, tw
                    print(f"r{rnd} {tags[idx]}->{cand} A={s:.5f}", flush=True)
        for ci in (0.65, 0.7, 0.8):
            s = ap_of(items, w, truth, ci, A)
            if s > best_a + 1e-5:
                best_a, iou = s, ci
                print(f"r{rnd} iou->{ci} A={s:.5f}", flush=True)

    wb = ap_of(items, [1.0] * len(items), truth, 0.75, B)
    print(json.dumps({"weights": dict(zip(tags, w)), "iou": iou,
                      "A": round(best_a, 5), "B_base": round(wb, 5),
                      "B_new": round(ap_of(items, w, truth, iou, B), 5)}, ensure_ascii=False), flush=True)

if __name__ == "__main__":
    main()
