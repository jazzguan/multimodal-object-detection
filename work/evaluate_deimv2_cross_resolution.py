"""Test one fixed B-focused cross-resolution DEIMv2 native complement.

Adds only the historical DEIMv2-L 640 epoch-2 native predictions to the locked
896 epoch-3/4 average. The dual-RT-DETR small source and every outer fusion
choice remain unchanged. This is the final model-averaging trial in this line.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
WORK = ROOT / "work"

import ensemble
from auto_pipeline import BASE_MEMBERS, load_members, scaled
from evaluate_deimv2_epoch_average import load_deim
from evaluate_deimv2_small_complement import (
    combine_small, coverage75, load_rgb896, only_small,
)
from evaluate_small_medoid import load_raw_predictions, metrics
from goal_candidate import scene_folds, score, small_box_coverage, use_small_boxes

CACHE = WORK / "fusion-geometry-cache"
OUT = WORK / "deimv2-crossres-rtdualsmall.val.json"
SUMMARY = WORK / "deimv2-crossres-rtdualsmall.summary.json"


def load_deim640_epoch2(device):
    cache = CACHE / "deimv2-l-640-epoch2-val.json"
    if cache.exists():
        prediction = json.loads(cache.read_text(encoding="utf-8"))
    else:
        from evaluate_edgecrafter_trial import predict as predict_native

        options = SimpleNamespace(
            upstream=WORK / "external" / "DEIMv2",
            config=WORK / "deimv2-l-640-goal-v1" / "config.yml",
            checkpoint=WORK / "deimv2-l-640-goal-v1" / "run" / "checkpoint0001.pth",
            device=str(device), limit=None,
        )
        prediction = predict_native(options, "val")
        assert len(prediction) == 400
        cache.write_text(json.dumps(prediction, separators=(",", ":")), encoding="utf-8")
    assert len(prediction) == 400
    return prediction


def main():
    if OUT.exists() or SUMMARY.exists():
        raise FileExistsError("Cross-resolution output already exists")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    detail, _ = load_raw_predictions(device)
    rgb896 = load_rgb896(device)
    epoch3 = load_deim(3, device)
    epoch4 = load_deim(4, device)
    epoch2_640 = load_deim640_epoch2(device)

    base = load_members("val", str(device).replace("cuda:", ""))
    original, size = base["y11s1152"]
    updated = ensemble.predictions(
        WORK / "runs" / "local-yolo11m-960-goal-v1" / "weights" / "best.pt",
        "val", size, str(device).replace("cuda:", ""),
    )
    base["y11s1152"] = (use_small_boxes(original, updated), size)
    base["26m960"] = (
        ensemble.predictions(
            WORK / "runs" / "local-26l-960-ft-v1" / "weights" / "best.pt",
            "val", 960, str(device).replace("cuda:", ""),
        ), 960,
    )
    weight = next(weight for tag, _, _, weight, _ in BASE_MEMBERS if tag == "p2_960")
    small_native = ensemble.fuse([only_small(detail), only_small(rgb896)], 0.75)
    fr_prediction = combine_small(base["fr768"][0], small_native)

    def outer(native):
        updated_base = dict(base)
        updated_base["p2_960"] = (use_small_boxes(native, base["p2_960"][0]), 896)
        return ensemble.fuse(
            [fr_prediction if tag == "fr768" else prediction for tag, (prediction, _) in updated_base.items()],
            0.75,
        )

    native34 = ensemble.fuse([scaled(epoch3, weight), scaled(epoch4, weight)], 0.75)
    native_cross = ensemble.fuse(
        [scaled(epoch3, weight), scaled(epoch4, weight), scaled(epoch2_640, weight)], 0.75,
    )
    control = outer(native34)
    candidate = outer(native_cross)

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
    print("896_e34_control", score(control, truth, halves), small_box_coverage(control, truth), flush=True)
    print("cross_resolution", score(candidate, truth, halves), small_box_coverage(candidate, truth), flush=True)
    assert round(control_metrics["val"], 5) == 0.52193
    assert control75 == 669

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
        "hypothesis": "The historically B-strong DEIMv2-L 640 epoch 2 adds complementary medium/large localization to the 896 epoch-3/4 average while the dual-RT-DETR small source stays fixed.",
        "native_members": ["DEIMv2-L-896-epoch3", "DEIMv2-L-896-epoch4", "DEIMv2-L-640-epoch2"],
        "native_weights": "equal",
        "native_iou": 0.75,
        "outer_iou": 0.75,
        "reference": {**reference_metrics, "small75": reference75},
        "control": {**control_metrics, "small75": control75},
        "candidate": {**candidate_metrics, "small75": candidate75},
        "gate": gate,
        "passed": passed,
        "prediction_output": str(OUT),
        "test_inference_performed": False,
        "submission_created": False,
        "next_if_failed": "Stop this model-averaging direction rather than search weights or thresholds on the validation set.",
    }
    SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"gate": gate, "passed": passed}, indent=2), flush=True)


if __name__ == "__main__":
    main()
