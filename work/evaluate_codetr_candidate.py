from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
WORK = ROOT / "work"
EXP = WORK / "codetr-swint3x-896-e8-v1"

import ensemble  # noqa: E402
from auto_pipeline import BASE_MEMBERS, load_members, scaled  # noqa: E402
from goal_candidate import SMALL_AREA, is_small, scene_folds, small_box_coverage, use_small_boxes  # noqa: E402

EXPECTED_REFERENCE = {
    "val": 0.5237959079736901,
    "A": 0.5179547442548621,
    "B": 0.5233048809248683,
    "small75": 672,
}
EXPECTED_DUAL_REFERENCE = {
    "val": 0.5280642414004443,
    "A": 0.5335044312537268,
    "B": 0.5252107328123473,
    "small75": 706,
}


def small75(prediction, truth) -> int:
    return int(re.search(r"small@75=(\d+)/", small_box_coverage(prediction, truth)).group(1))


def load_dual_members(split, device):
    base = load_members(split, device)
    original, size = base["y11s1152"]
    updated = ensemble.predictions(WORK / "runs/local-yolo11m-960-goal-v1/weights/best.pt", split, size, device)
    base["y11s1152"] = (use_small_boxes(original, updated), size)
    base["26m960"] = (
        ensemble.predictions(WORK / "runs/local-26l-960-ft-v1/weights/best.pt", split, 960, device), 960,
    )
    return base


def outer(base, detail, native_scaled, keep_original_small=True, extra=None):
    updated = dict(base)
    native = use_small_boxes(native_scaled, updated["p2_960"][0]) if keep_original_small else native_scaled
    updated["p2_960"] = (native, 896)
    detail_small = use_small_boxes(updated["fr768"][0], detail)
    members = [detail_small if tag == "fr768" else prediction for tag, (prediction, _) in updated.items()]
    if extra is not None:
        members.append(extra)
    return ensemble.fuse(members, 0.75)


def can_cover_small(row):
    x0, y0, x1, y1 = row[1:5]
    # Even with full containment, IoU cannot exceed the smaller/larger area ratio.
    return (x1 - x0) * (y1 - y0) <= SMALL_AREA / 0.75


def protect_small(reference, supplemented, novel=None):
    """Retain reference boxes that could match a small target at IoU 0.75."""
    result = {}
    for name, rows in reference.items():
        protected = [row for row in rows if can_cover_small(row)]
        small_by_class = {cls: np.asarray([r[1:5] for r in protected if r[0] == cls])
                          for cls in {r[0] for r in protected}}
        additions = []
        for row in supplemented[name]:
            if can_cover_small(row):
                continue
            boxes = small_by_class.get(row[0])
            if boxes is not None and ensemble.iou(np.asarray(row[1:5]), boxes).max() >= 0.75:
                continue
            additions.append([*row[:5], min(1.0, row[5] * 8 / 7)])
        if novel is not None:
            for row in novel[name]:
                if not is_small(row[1:5]):
                    continue
                boxes = np.asarray([r[1:5] for r in (*rows, *additions) if r[0] == row[0]])
                if not len(boxes) or ensemble.iou(np.asarray(row[1:5]), boxes).max() < 0.75:
                    additions.append([*row[:5], row[5] / 7])
        additions.sort(key=lambda row: -row[5])
        result[name] = sorted([*protected, *additions[:100 - len(protected)]], key=lambda row: -row[5])
    return result


def main() -> None:
    from evaluate_small_medoid import metrics

    parser = argparse.ArgumentParser()
    parser.add_argument("candidate", type=Path, help="Normalized validation prediction JSON")
    parser.add_argument("--family", choices=("codetr", "infrared"), default="codetr")
    parser.add_argument("--codetr-large-supplement", action="store_true",
                        help="Evaluate only Co-DETR as an additional medium/large member")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=EXP / "evaluation-summary.json")
    parser.add_argument("--reference", choices=("deim-p2", "deim-dual"), default="deim-dual")
    args = parser.parse_args()
    if args.codetr_large_supplement and args.family != "codetr":
        parser.error("--codetr-large-supplement requires Co-DETR predictions")
    if args.output.exists():
        raise FileExistsError(args.output)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device_arg = str(device).replace("cuda:", "")
    candidate = json.loads(args.candidate.read_text(encoding="utf-8"))
    native_path = WORK / "deimv2-l-896-e8-goal-v2" / "epoch8-native.val.json"
    deim8 = json.loads(native_path.read_text(encoding="utf-8"))
    if args.reference == "deim-dual":
        detail = deim8
        expected = EXPECTED_DUAL_REFERENCE
        saved_reference_path = WORK / "candidates" / "DEIM896E8-DUAL-52806" / "validation.json"
    else:
        from evaluate_small_medoid import load_raw_predictions

        detail, _ = load_raw_predictions(device)
        expected = EXPECTED_REFERENCE
        saved_reference_path = WORK / "deimv2-l-896-e8-goal-v2-epoch8.val.json"
    saved_reference = json.loads(saved_reference_path.read_text(encoding="utf-8"))
    if len(candidate) != 400 or candidate.keys() != deim8.keys() or candidate.keys() != saved_reference.keys():
        raise ValueError("Validation predictions must use the same 400 images as the official reference")

    base = load_dual_members("val", device_arg)
    weight = next(weight for tag, _, _, weight, _ in BASE_MEMBERS if tag == "p2_960")
    truth = ensemble.labels()
    folds = scene_folds(truth)
    current_native = scaled(deim8, weight)
    reference = outer(base, detail, current_native, keep_original_small=True)
    reference_metrics = metrics(reference, truth, folds)
    reference_metrics["small75"] = small75(reference, truth)
    for key in ("val", "A", "B"):
        assert abs(reference_metrics[key] - expected[key]) < 1e-9, (key, reference_metrics[key])
    assert reference_metrics["small75"] == expected["small75"]

    prefix = "co" if args.family == "codetr" else "ir"
    weighted = scaled(candidate, weight)
    if args.codetr_large_supplement:
        extra = {name: [row for row in rows if not is_small(row[1:5])] for name, rows in weighted.items()}
        supplemented = outer(base, detail, current_native, extra=extra)
        predictions = {
            "co_large_supplement": supplemented,
            "co_large_protected_small": protect_small(reference, supplemented),
            "co_large_protected_novel_small": protect_small(reference, supplemented, weighted),
        }
    else:
        predictions = {
            f"{prefix}_fr_small_swap": outer(base, candidate, current_native, keep_original_small=True),
            f"{prefix}_large_swap": outer(base, detail, weighted, keep_original_small=True),
            f"{prefix}_full_swap": outer(base, detail, weighted, keep_original_small=False),
            f"{prefix}_deim_native_large_swap": outer(
                base,
                detail,
                ensemble.fuse([current_native, weighted], 0.75),
                keep_original_small=True,
            ),
        }
    if args.family == "infrared":
        ir_small = {name: [row for row in rows if is_small(row[1:5])] for name, rows in weighted.items()}
        predictions["ir_small_supplement"] = outer(base, detail, current_native, extra=ir_small)

    native_metrics = metrics(candidate, truth, folds)
    native_metrics["small75"] = small75(candidate, truth)
    rows = {}
    for name, prediction in predictions.items():
        row = metrics(prediction, truth, folds)
        row["small75"] = small75(prediction, truth)
        row["passed"] = bool(
            row["val"] >= reference_metrics["val"] + 0.002
            and row["A"] >= reference_metrics["A"]
            and row["B"] >= reference_metrics["B"]
            and row["small75"] > reference_metrics["small75"]
        )
        rows[name] = row
        print(name, row, flush=True)

    eligible = [name for name, row in rows.items() if row["passed"]]
    selected = max(eligible, key=lambda name: (rows[name]["val"], rows[name]["small75"])) if eligible else None
    if selected:
        prediction_output = args.output.with_name(f"{args.output.stem}.{selected}.val.json")
        with prediction_output.open("x", encoding="utf-8") as handle:
            json.dump(predictions[selected], handle, separators=(",", ":"))
    else:
        prediction_output = None

    summary = {
        "candidate_predictions": str(args.candidate),
        "checkpoint": str(args.checkpoint),
        "reference_native_predictions": str(native_path),
        "reference_recipe": args.reference,
        "reference": reference_metrics,
        f"native_{args.family}": native_metrics,
        "fixed_modes": rows,
        "outer_members": 8 if args.codetr_large_supplement or selected == "ir_small_supplement" else 7,
        "outer_iou": 0.75,
        "native_iou": 0.75,
        "weight_or_threshold_sweep": False,
        "selected_mode": selected,
        "selected_prediction": None if prediction_output is None else str(prediction_output),
        "gate": "val >= reference + 0.002; A/B do not regress; small@75 strictly improves",
        "test1000_performed": False,
        "submission_created": False,
    }
    args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"selected_mode": selected, "reference": reference_metrics, "native": native_metrics}, indent=2))


if __name__ == "__main__":
    main()
