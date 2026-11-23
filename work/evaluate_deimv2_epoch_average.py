"""Evaluate one fixed, equal-weight adjacent-epoch DEIMv2 896 native ensemble.

The only change from epoch-3 candidate is replacing its native medium/large P2
predictions with the IoU-0.75 average of epochs 3 and 4. All outer members,
weights, size routing and the outer IoU threshold remain locked.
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
from evaluate_small_medoid import load_raw_predictions, metrics
from goal_candidate import scene_folds, score, small_box_coverage, use_small_boxes

RUN = WORK / "deimv2-l-896-goal-v1" / "run"
CONFIG = WORK / "deimv2-l-896-goal-v1" / "config.yml"
UPSTREAM = WORK / "external" / "DEIMv2"
CACHE = WORK / "fusion-geometry-cache"
OUT = WORK / "deimv2-l-896-e34native.val.json"
SUMMARY = WORK / "deimv2-l-896-e34native.summary.json"


def load_deim(epoch, device):
    cache = CACHE / f"deimv2-l-896-epoch{epoch}-val.json"
    if cache.exists():
        prediction = json.loads(cache.read_text(encoding="utf-8"))
    else:
        from evaluate_edgecrafter_trial import predict as predict_native

        options = SimpleNamespace(
            upstream=UPSTREAM, config=CONFIG,
            checkpoint=RUN / f"checkpoint{epoch - 1:04d}.pth",
            device=str(device), limit=None,
        )
        prediction = predict_native(options, "val")
        assert len(prediction) == 400
        cache.write_text(json.dumps(prediction, separators=(",", ":")), encoding="utf-8")
    assert len(prediction) == 400
    return prediction


def assemble(base, detail, native, weight):
    updated = dict(base)
    native = use_small_boxes(scaled(native, weight), updated["p2_960"][0])
    updated["p2_960"] = (native, 896)
    detail = use_small_boxes(updated["fr768"][0], detail)
    return ensemble.fuse(
        [detail if tag == "fr768" else prediction for tag, (prediction, _) in updated.items()],
        0.75,
    )


def main():
    if OUT.exists() or SUMMARY.exists():
        raise FileExistsError("Epoch-average output already exists")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    detail, edge = load_raw_predictions(device)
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
        ),
        960,
    )
    weight = next(weight for tag, _, _, weight, _ in BASE_MEMBERS if tag == "p2_960")
    truth = ensemble.labels()
    halves = scene_folds(truth)

    reference = assemble(base, detail, edge, weight)
    single3 = assemble(base, detail, epoch3, weight)
    # Equal-weight native fusion preserves the P2 slot's total model count:
    # matched scores are averaged over two DEIM snapshots, not added to the
    # outer seven-member ensemble as an eighth member.
    native34 = ensemble.fuse([scaled(epoch3, weight), scaled(epoch4, weight)], 0.75)
    native34 = use_small_boxes(native34, base["p2_960"][0])
    updated = dict(base)
    updated["p2_960"] = (native34, 896)
    detail_small = use_small_boxes(updated["fr768"][0], detail)
    averaged = ensemble.fuse(
        [detail_small if tag == "fr768" else prediction for tag, (prediction, _) in updated.items()],
        0.75,
    )

    reference_metrics = metrics(reference, truth, halves)
    single3_metrics = metrics(single3, truth, halves)
    averaged_metrics = metrics(averaged, truth, halves)
    print("reference", score(reference, truth, halves), small_box_coverage(reference, truth), flush=True)
    print("epoch3", score(single3, truth, halves), small_box_coverage(single3, truth), flush=True)
    print("epoch34_native_average", score(averaged, truth, halves), small_box_coverage(averaged, truth), flush=True)
    assert round(reference_metrics["val"], 5) == 0.51965
    assert round(single3_metrics["val"], 5) == 0.52167

    OUT.write_text(json.dumps(averaged, separators=(",", ":")), encoding="utf-8")
    summary = {
        "hypothesis": "Equal-weight adjacent-epoch native averaging stabilizes DEIMv2 localization without changing the outer ensemble, size cutoff, weights, or IoU thresholds.",
        "change": "Replace only DEIMv2 epoch-3 native predictions with the IoU-0.75 equal-weight native fusion of epochs 3 and 4.",
        "reference": reference_metrics,
        "epoch3": single3_metrics,
        "epoch34_native_average": averaged_metrics,
        "delta_from_reference": {
            key: averaged_metrics[key] - reference_metrics[key] for key in ("val", "A", "B")
        },
        "prediction_output": str(OUT),
        "outer_members": 7,
        "native_members": 2,
        "native_iou": 0.75,
        "outer_iou": 0.75,
        "small_area_cutoff": 0.0025,
        "test_inference_performed": False,
        "submission_created": False,
    }
    SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["delta_from_reference"], indent=2), flush=True)


if __name__ == "__main__":
    main()
