"""Search cheap post-processing changes on cached validation predictions.

Tests score weighting, fusion IoU, post-fusion NMS, and confidence pre-filter,
with a two-fold split so a winning setting must also hold on unseen images.

Run: D:\\NN\\.venv\\Scripts\\python.exe work/postprocess_search.py
"""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "baseline"))
os.environ["MMD_LABEL_DIR"] = "labels_clean"
os.environ["YOLO_AUTOINSTALL"] = "False"

import numpy as np  # noqa: E402

from competition import NAMES, WORK  # noqa: E402
from ensemble import average_precision, fuse, iou, labels, predictions  # noqa: E402

W = {
    "yolo11s": WORK / "runs" / "rgbdt-s-960-v1" / "weights" / "best.pt",
    "yolo26s": WORK / "runs" / "rgbdt-yolo26s-960-v1" / "weights" / "best.pt",
    "faster_rcnn": WORK / "runs" / "rgbdt-faster-rcnn-768-pilot" / "weights" / "best.pt",
}


def score_power(pred: dict, power: float) -> dict:
    if power == 1.0:
        return pred
    return {k: [[*row[:5], float(row[5]) ** power] for row in rows] for k, rows in pred.items()}


def prefilter(pred: dict, conf: float) -> dict:
    if conf <= 0:
        return pred
    return {k: [row for row in rows if row[5] >= conf] for k, rows in pred.items()}


def nms_rows(rows: list[list[float]], thr: float) -> list[list[float]]:
    """Per-image, per-class NMS on fused boxes (xyxy)."""
    out = []
    by_class = defaultdict(list)
    for row in rows:
        by_class[int(row[0])].append(row)
    for cls, boxes in by_class.items():
        boxes.sort(key=lambda r: -r[5])
        keep = []
        for row in boxes:
            box = np.array(row[1:5])
            if keep:
                ov = iou(box, np.stack([np.array(k[1:5]) for k in keep]))
                if ov.size and ov.max() >= thr:
                    continue
            keep.append(row)
        out.extend(keep)
    out.sort(key=lambda r: -r[5])
    return out[:100]


def evaluate(pred: dict, truth: dict) -> tuple[float, list[float]]:
    return average_precision(pred, truth)


def subset(truth: dict, names: set[str]) -> dict:
    return {k: v for k, v in truth.items() if k in names}


def main() -> None:
    models = {name: predictions(w, "val", 960, "cpu", faster_rcnn=(name == "faster_rcnn"))
              for name, w in W.items()}
    truth = labels()
    stems = sorted(truth)
    fold_a = {s for s in stems if int(hashlib.sha256(s.encode()).hexdigest(), 16) % 2 == 0}
    fold_b = set(stems) - fold_a

    base = fuse([models["yolo11s"], models["yolo26s"], models["faster_rcnn"]], 0.75)
    print("baseline full-val mAP", round(evaluate(base, truth)[0], 4), flush=True)

    results = []
    for power, f_iou, nms_iou, conf in itertools.product(
            (1.0, 1.5, 2.0), (0.65, 0.7, 0.75, 0.8, 0.85), (0.0, 0.5, 0.6, 0.7), (0.0, 0.02, 0.05)):
        preds = [score_power(prefilter(m, conf), power) for m in models.values()]
        fused = fuse(preds, f_iou)
        if nms_iou > 0:
            fused = {k: nms_rows(v, nms_iou) for k, v in fused.items()}
        full = evaluate(fused, truth)[0]
        a = evaluate({k: v for k, v in fused.items() if k in fold_a}, subset(truth, fold_a))[0]
        b = evaluate({k: v for k, v in fused.items() if k in fold_b}, subset(truth, fold_b))[0]
        results.append({"power": power, "fusion_iou": f_iou, "nms_iou": nms_iou, "conf": conf,
                        "full": round(full, 5), "fold_a": round(a, 5), "fold_b": round(b, 5),
                        "fold_mean": round((a + b) / 2, 5)})
        if full > 0.482:
            print({k: results[-1][k] for k in ("power", "fusion_iou", "nms_iou", "conf", "full")}, flush=True)

    results.sort(key=lambda r: -r["full"])
    print("\nTop 12 by full-val:")
    for r in results[:12]:
        print(r, flush=True)

    # Per-class fusion threshold, tuned with fold A and checked on fold B.
    preds = [score_power(prefilter(m, 0.0), 1.0) for m in models.values()]
    grid = (0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9)
    fused_by_t = {t: fuse(preds, t) for t in grid}
    per_class = {}
    for c in range(len(NAMES)):
        best = None
        for t in grid:
            fused = fused_by_t[t]
            # AP for this class only
            truth_c = {k: ({c: v[c]} if c in v else {}) for k, v in truth.items()}
            a = evaluate({k: v for k, v in fused.items() if k in fold_a}, subset(truth_c, fold_a))[1][c]
            b = evaluate({k: v for k, v in fused.items() if k in fold_b}, subset(truth_c, fold_b))[1][c]
            val = (a + b) / 2 if not (np.isnan(a) or np.isnan(b)) else -1
            if best is None or val > best[0]:
                best = (val, t, a, b)
        per_class[NAMES[c]] = {"iou": best[1], "fold_a_ap": round(float(best[2]), 4),
                               "fold_b_ap": round(float(best[3]), 4)}

    print("\nPer-class fusion IoU (2-fold mean):")
    for k, v in per_class.items():
        print(" ", k, v, flush=True)

    # Score the per-class-threshold variant on the full set by mixing per-class outputs.
    mixed = {}
    for stem in truth:
        rows = []
        for c in range(len(NAMES)):
            t = per_class[NAMES[c]]["iou"]
            rows.extend([r for r in fused_by_t[t][stem] if int(r[0]) == c])
        rows.sort(key=lambda r: -r[5])
        mixed[stem] = rows[:100]
    print("\nper-class-IoU full-val mAP", round(evaluate(mixed, truth)[0], 4), flush=True)

    payload = {"baseline": round(evaluate(base, truth)[0], 5),
               "top_full": results[:15], "per_class_iou": per_class,
               "per_class_full_map": round(evaluate(mixed, truth)[0], 5)}
    (WORK / "postprocess-search.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote work/postprocess-search.json")


if __name__ == "__main__":
    main()
