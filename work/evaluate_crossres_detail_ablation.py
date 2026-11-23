"""Final ablation for the cross-resolution recipe: restore the original detail small boxes.

No new model, threshold, weight, or inference is introduced. All native predictions
are read from verified caches. This determines whether the dual-small change,
rather than the cross-resolution medium/large change, caused the small@75 loss.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
WORK = ROOT / "work"

import ensemble
from auto_pipeline import BASE_MEMBERS, load_members, scaled
from evaluate_deimv2_cross_resolution import load_deim640_epoch2
from evaluate_deimv2_epoch_average import load_deim
from evaluate_deimv2_small_complement import combine_small, coverage75, load_rgb896, only_small
from evaluate_small_medoid import load_raw_predictions, metrics
from goal_candidate import scene_folds, score, small_box_coverage, use_small_boxes

OUT = WORK / "deimv2-crossres-detail-small.val.json"
SUMMARY = WORK / "deimv2-crossres-detail-small.summary.json"


def main():
    if OUT.exists() or SUMMARY.exists():
        raise FileExistsError("Detail-small ablation output already exists")
    device = torch.device("cpu")
    detail, _ = load_raw_predictions(device)
    rgb896 = load_rgb896(device)
    epoch3 = load_deim(3, device)
    epoch4 = load_deim(4, device)
    epoch2_640 = load_deim640_epoch2(device)

    base = load_members("val", "cpu")
    original, size = base["y11s1152"]
    updated = ensemble.predictions(
        WORK / "runs" / "local-yolo11m-960-goal-v1" / "weights" / "best.pt",
        "val", size, "cpu",
    )
    base["y11s1152"] = (use_small_boxes(original, updated), size)
    base["26m960"] = (
        ensemble.predictions(
            WORK / "runs" / "local-26l-960-ft-v1" / "weights" / "best.pt",
            "val", 960, "cpu",
        ), 960,
    )
    weight = next(weight for tag, _, _, weight, _ in BASE_MEMBERS if tag == "p2_960")
    native = ensemble.fuse(
        [scaled(epoch3, weight), scaled(epoch4, weight), scaled(epoch2_640, weight)], 0.75,
    )
    base["p2_960"] = (use_small_boxes(native, base["p2_960"][0]), 896)

    def outer(fr_prediction):
        return ensemble.fuse(
            [fr_prediction if tag == "fr768" else prediction for tag, (prediction, _) in base.items()],
            0.75,
        )

    candidate = outer(use_small_boxes(base["fr768"][0], detail))
    dual_small = ensemble.fuse([only_small(detail), only_small(rgb896)], 0.75)
    control = outer(combine_small(base["fr768"][0], dual_small))

    truth = ensemble.labels()
    halves = scene_folds(truth)
    reference = json.loads((WORK / "audit-51965-640.json").read_text(encoding="utf-8"))
    reference_metrics = metrics(reference, truth, halves)
    control_metrics = metrics(control, truth, halves)
    candidate_metrics = metrics(candidate, truth, halves)
    reference75 = coverage75(reference, truth)
    control75 = coverage75(control, truth)
    candidate75 = coverage75(candidate, truth)
    print("reference", score(reference, truth, halves), small_box_coverage(reference, truth), flush=True)
    print("dual_small_control", score(control, truth, halves), small_box_coverage(control, truth), flush=True)
    print("detail_small_ablation", score(candidate, truth, halves), small_box_coverage(candidate, truth), flush=True)
    assert round(control_metrics["val"], 5) == 0.52254
    assert control75 == 666

    gate = {
        "minimum_val": reference_metrics["val"] + 0.002,
        "minimum_small75": reference75 + 1,
        "minimum_A": reference_metrics["A"],
        "minimum_B": reference_metrics["B"],
    }
    passed = (
        candidate_metrics["val"] >= gate["minimum_val"]
        and candidate75 >= gate["minimum_small75"]
        and candidate_metrics["A"] >= gate["minimum_A"]
        and candidate_metrics["B"] >= gate["minimum_B"]
    )
    OUT.write_text(json.dumps(candidate, separators=(",", ":")), encoding="utf-8")
    summary = {
        "hypothesis": "The dual-small native fusion, not the cross-resolution medium/large fusion, caused the small@75 loss; restoring the original detail small boxes may preserve the cross-resolution gains.",
        "reference": {**reference_metrics, "small75": reference75},
        "dual_small_control": {**control_metrics, "small75": control75},
        "candidate": {**candidate_metrics, "small75": candidate75},
        "gate": gate,
        "passed": passed,
        "prediction_output": str(OUT),
        "test_inference_performed": False,
        "submission_created": False,
        "next": "If failed, stop model averaging. If passed, reproduce the exact recipe on Test1000 and run all package checks before any submission.",
    }
    SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"gate": gate, "passed": passed}, indent=2), flush=True)


if __name__ == "__main__":
    main()
