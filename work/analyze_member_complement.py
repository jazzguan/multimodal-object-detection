"""Measure existing members' oracle coverage on shared coarse small-box misses."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import ensemble
from auto_pipeline import load_members
from goal_candidate import use_small_boxes

WORK = ROOT / "work"
RECORDS = WORK / "audit-shared-small-v1" / "coarse-records.json"
OUT = WORK / "audit-shared-small-v1" / "member-complement.json"


def best_iou(box, rows, cls):
    candidates = [row for row in rows if int(row[0]) == cls]
    if not candidates:
        return 0.0
    return float(max(ensemble.iou(np.asarray(box), np.asarray([row[1:5] for row in candidates])), default=0.0))


def main():
    records = json.loads(RECORDS.read_text(encoding="utf-8"))
    models = {tag: prediction for tag, (prediction, _) in load_members("val", "cpu").items()}
    p2_small = WORK / "runs" / "local-p2-960-smallcrops-goal-v1" / "weights" / "best.pt"
    y11m = WORK / "runs" / "local-yolo11m-960-goal-v1" / "weights" / "best.pt"
    y26l = WORK / "runs" / "local-26l-960-ft-v1" / "weights" / "best.pt"
    for tag, path, size in (("p2_smallcrops_960", p2_small, 960), ("y11m_1152", y11m, 1152), ("y26l_960", y26l, 960)):
        if path.is_file():
            models[tag] = ensemble.predictions(path, "val", size, "cpu")
    models["old_fused"] = json.loads((WORK / "audit-51965-640.json").read_text(encoding="utf-8"))
    models["new_fused"] = json.loads((WORK / "audit-51981-896.json").read_text(encoding="utf-8"))
    result = {"records": len(records), "models": {}}
    per_model_ious = {}
    for tag, prediction in models.items():
        ious = [best_iou(row["gt"], prediction[row["image"]], row["class"]) for row in records]
        per_model_ious[tag] = ious
        result["models"][tag] = {
            "covered50": int(sum(value >= 0.50 for value in ious)),
            "covered75": int(sum(value >= 0.75 for value in ious)),
            "covered90": int(sum(value >= 0.90 for value in ious)),
            "better_than_both_by_005": int(sum(value >= max(row["old_iou"], row["new_iou"]) + 0.05
                                                for value, row in zip(ious, records))),
            "median_iou": float(np.median(ious)),
        }
    raw_tags = [tag for tag in models if not tag.endswith("_fused")]
    union_ious = [max(per_model_ious[tag][index] for tag in raw_tags) for index in range(len(records))]
    best_tags = [raw_tags[int(np.argmax([per_model_ious[tag][index] for tag in raw_tags]))]
                 for index in range(len(records))]
    result["union_of_raw_members"] = {
        "covered50": int(sum(value >= 0.50 for value in union_ious)),
        "covered75": int(sum(value >= 0.75 for value in union_ious)),
        "covered90": int(sum(value >= 0.90 for value in union_ious)),
        "median_iou": float(np.median(union_ious)),
        "best_model_counts_at_75": {tag: int(sum(best == tag and value >= 0.75 for best, value in zip(best_tags, union_ious)))
                                      for tag in raw_tags},
    }
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
