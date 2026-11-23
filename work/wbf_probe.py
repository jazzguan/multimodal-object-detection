"""Val probe: Weighted Box Fusion instead of NMS for the 7-member ensemble."""

import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

import ensemble
from auto_pipeline import load_members

def iou(a, b):
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1]); x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    w = max(0.0, x2 - x1); h = max(0.0, y2 - y1)
    inter = w * h
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0

def wbf(models, thr, mode):
    n = len(models)
    out = {}
    names = set().union(*[set(m) for m in models])
    for name in names:
        rows = []
        for m in models:
            for r in m.get(name, []):
                rows.append(r)
        fused = []
        for c in range(12):
            cls_rows = [r for r in rows if r[0] == c]
            if not cls_rows:
                continue
            cls_rows.sort(key=lambda r: -r[5])
            clusters = []
            for r in cls_rows:
                box = r[1:5]
                best_i, best_iou = -1, thr
                for i, cl in enumerate(clusters):
                    v = iou(box, cl["box"])
                    if v > best_iou:
                        best_i, best_iou = i, v
                if best_i < 0:
                    clusters.append({"box": list(box), "w": r[5], "sum": np.array(box) * r[5], "n": 1, "s": r[5]})
                else:
                    cl = clusters[best_i]
                    cl["sum"] += np.array(box) * r[5]
                    cl["w"] += r[5]
                    cl["n"] += 1
                    cl["s"] += r[5]
                    cl["box"] = list(cl["sum"] / cl["w"])
            for cl in clusters:
                box = list(cl["sum"] / cl["w"])
                score = cl["s"] / n if mode == "avg" else cl["s"] / n * min(1.0, cl["n"] / 3.0)
                fused.append([c, *box, float(score)])
        out[name] = fused
    return out

def main():
    items = load_members("val", "0")
    models = [p for p, _ in items.values()]
    truth = ensemble.labels()
    print("base nms:", round(ensemble.average_precision(ensemble.fuse(models, 0.75), truth)[0], 5), flush=True)
    best = None
    for thr, mode in itertools.product((0.5, 0.55, 0.6, 0.65, 0.7), ("avg", "pen")):
        ap = ensemble.average_precision(wbf(models, thr, mode), truth)[0]
        print(f"wbf thr={thr} mode={mode} ap={ap:.5f}", flush=True)
        if best is None or ap > best[0]:
            best = (ap, thr, mode)
    print("BEST", best)

if __name__ == "__main__":
    main()
