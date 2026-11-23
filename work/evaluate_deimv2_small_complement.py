"""Test one fixed small-box complement on the locked DEIMv2 epoch-average recipe.

Only the fr768 small-box source changes: detail RT-DETR 640 and the existing
RGB RT-DETR 896 are filtered to SMALL_AREA first, then fused equally at IoU
0.75. No threshold, outer member, medium/large prediction or weight is tuned.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys

import torch
from transformers import RTDetrV2Config, RTDetrV2ForObjectDetection, RTDetrImageProcessor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
WORK = ROOT / "work"

import competition
import ensemble
from auto_pipeline import BASE_MEMBERS, load_members, scaled
from evaluate_deimv2_epoch_average import load_deim
from evaluate_small_medoid import load_raw_predictions, metrics
from goal_candidate import SMALL_AREA, is_small, scene_folds, score, small_box_coverage, use_small_boxes
from rtdetr_trial import predict

CACHE = WORK / "fusion-geometry-cache"
RGB896 = WORK / "runs" / "rtdetr-goal-rgb896-e5init-v1" / "best.pt"
OUT = WORK / "deimv2-e34-rtdetail896small.val.json"
SUMMARY = WORK / "deimv2-e34-rtdetail896small.summary.json"


def load_rgb896(device):
    cache = CACHE / "rtdetr-rgb896-e4-val.json"
    if cache.exists():
        prediction = json.loads(cache.read_text(encoding="utf-8"))
    else:
        names = dict(enumerate(competition.NAMES))
        config = RTDetrV2Config.from_pretrained(
            WORK / "external" / "rtdetr-v2-r18", local_files_only=True,
            id2label=names, label2id={name: index for index, name in names.items()},
            num_labels=len(names),
        )
        model = RTDetrV2ForObjectDetection(config)
        state = torch.load(RGB896, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"], strict=True)
        processor = RTDetrImageProcessor.from_pretrained(
            WORK / "external" / "rtdetr-v2-r18", local_files_only=True,
            size={"height": 896, "width": 896},
        )
        prediction = predict(model.to(device), processor, "val", device, benchmark=True)
        assert len(prediction) == 400
        cache.write_text(json.dumps(prediction, separators=(",", ":")), encoding="utf-8")
    assert len(prediction) == 400
    return prediction


def only_small(prediction):
    return {name: [row for row in rows if is_small(row[1:5])] for name, rows in prediction.items()}


def without_small(prediction):
    return {name: [row for row in rows if not is_small(row[1:5])] for name, rows in prediction.items()}


def combine_small(original, small_source):
    large = without_small(original)
    return {name: large[name] + small_source[name] for name in large}


def coverage75(prediction, truth):
    text = small_box_coverage(prediction, truth)
    return int(re.search(r"small@75=(\d+)/", text).group(1))


def main():
    if OUT.exists() or SUMMARY.exists():
        raise FileExistsError("Small-complement output already exists")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    detail, _ = load_raw_predictions(device)
    rgb896 = load_rgb896(device)
    epoch3 = load_deim(3, device)
    epoch4 = load_deim(4, device)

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
    native34 = ensemble.fuse([scaled(epoch3, weight), scaled(epoch4, weight)], 0.75)
    base["p2_960"] = (use_small_boxes(native34, base["p2_960"][0]), 896)

    def outer(fr_prediction):
        return ensemble.fuse(
            [fr_prediction if tag == "fr768" else prediction for tag, (prediction, _) in base.items()],
            0.75,
        )

    detail_control = outer(use_small_boxes(base["fr768"][0], detail))
    small_native = ensemble.fuse([only_small(detail), only_small(rgb896)], 0.75)
    candidate = outer(combine_small(base["fr768"][0], small_native))

    truth = ensemble.labels()
    halves = scene_folds(truth)
    reference = json.loads((WORK / "audit-51965-640.json").read_text(encoding="utf-8"))
    reference_metrics = metrics(reference, truth, halves)
    control_metrics = metrics(detail_control, truth, halves)
    candidate_metrics = metrics(candidate, truth, halves)
    reference75 = coverage75(reference, truth)
    control75 = coverage75(detail_control, truth)
    candidate75 = coverage75(candidate, truth)
    print("reference", score(reference, truth, halves), small_box_coverage(reference, truth), flush=True)
    print("detail_control", score(detail_control, truth, halves), small_box_coverage(detail_control, truth), flush=True)
    print("dual_rtdetr_small", score(candidate, truth, halves), small_box_coverage(candidate, truth), flush=True)
    assert round(reference_metrics["val"], 5) == 0.51965
    assert round(control_metrics["val"], 5) == 0.52166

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
        "hypothesis": "Equal-weight native fusion of detail-640 and RGB-896 small boxes adds complementary high-IoU localization without changing any medium/large prediction or outer fusion parameter.",
        "small_area": SMALL_AREA,
        "small_native_iou": 0.75,
        "outer_iou": 0.75,
        "reference": {**reference_metrics, "small75": reference75},
        "detail_control": {**control_metrics, "small75": control75},
        "candidate": {**candidate_metrics, "small75": candidate75},
        "gate": gate,
        "passed": passed,
        "prediction_output": str(OUT),
        "test_inference_performed": False,
        "submission_created": False,
    }
    SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"gate": gate, "passed": passed}, indent=2), flush=True)


if __name__ == "__main__":
    main()
