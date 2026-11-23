"""Reproduce a validated Co-DETR supplement on Test1000."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from evaluate_codetr_candidate import BASE_MEMBERS, WORK, can_cover_small, load_dual_members, outer, protect_small, scaled
from evaluate_edgecrafter_trial import predict
from evaluate_infrared_increment import add_novel_boxes, rescore_with_agreement
from goal_candidate import is_small
import ensemble


def combine_codetr(base, native, co, mode, *, medium_native=None):
    weight = next(weight for tag, _, _, weight, _ in BASE_MEMBERS if tag == "p2_960")
    current = scaled(native, weight)
    reference = outer(base, native, current)
    weighted = scaled(co, weight)
    extra = {name: [row for row in rows if not is_small(row[1:5])] for name, rows in weighted.items()}
    medium = current if medium_native is None else scaled(medium_native, weight)
    supplemented = outer(base, native, medium, extra=extra)
    if mode == "co_large_supplement":
        return supplemented
    novel = weighted if mode == "co_large_protected_novel_small" else None
    return protect_small(reference, supplemented, novel)


def keep_reference_small(reference, candidate):
    """Keep the scored small boxes from one completed ensemble and large boxes from another."""
    output = {}
    for name, rows in reference.items():
        small = [row for row in rows if can_cover_small(row)]
        small_by_class = {label: np.asarray([row[1:5] for row in small if row[0] == label])
                          for label in {row[0] for row in small}}
        large = []
        for row in candidate[name]:
            if can_cover_small(row):
                continue
            boxes = small_by_class.get(row[0])
            if boxes is None or ensemble.iou(np.asarray(row[1:5]), boxes).max() < 0.75:
                large.append(row)
        output[name] = sorted(small + large[:100 - len(small)], key=lambda row: -row[5])
    return output


def agreement_prediction(base, native, query, roi, *, medium_native=None):
    combined = combine_codetr(base, native, query, "co_large_protected_novel_small", medium_native=medium_native)
    return rescore_with_agreement(add_novel_boxes(combined, roi, small_only=False), native, query)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--codetr-predictions", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--deim-config", type=Path, required=True)
    parser.add_argument("--deim-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--roi-predictions", type=Path)
    parser.add_argument("--agreement-validation", type=Path)
    parser.add_argument("--locked-agreement-validation", type=Path)
    parser.add_argument("--small-supplement-predictions", type=Path)
    args = parser.parse_args()
    if args.output.name != "results.zip" or args.output.exists():
        parser.error("Use a new output path named results.zip")
    if bool(args.roi_predictions) != bool(args.agreement_validation):
        parser.error("Agreement requires both ROI predictions and the passed validation report")
    if bool(args.locked_agreement_validation) != bool(args.small_supplement_predictions):
        parser.error("A replacement with small-box supplementation requires its passed validation report")
    if args.locked_agreement_validation and not args.agreement_validation:
        parser.error("A replacement requires the original agreement result as the control")
    summary = json.loads(args.validation.read_text(encoding="utf-8"))
    mode = summary["selected_mode"]
    modes = ("co_large_supplement", "co_large_protected_small", "co_large_protected_novel_small")
    if mode not in modes or not summary["fixed_modes"][mode]["passed"] or summary["reference_recipe"] != "deim-dual":
        parser.error("The validation report must pass the DEIM dual reference gate")
    co = json.loads(args.codetr_predictions.read_text(encoding="utf-8"))
    paths = ensemble.files("test")
    if len(paths) != 1000 or co.keys() != {path.stem for path in paths}:
        raise ValueError("Co-DETR predictions must match Test1000 exactly")
    if args.roi_predictions:
        agreement = json.loads(args.agreement_validation.read_text(encoding="utf-8"))
        if not agreement["passed"] or abs(agreement["reference"]["val"] - summary["fixed_modes"][mode]["val"]) > 1e-9:
            raise ValueError("The agreement report must qualify against this exact ensemble")
        roi = json.loads(args.roi_predictions.read_text(encoding="utf-8"))
        if roi.keys() != co.keys():
            raise ValueError("ROI predictions must match Test1000 exactly")
    if args.locked_agreement_validation:
        replacement = json.loads(args.locked_agreement_validation.read_text(encoding="utf-8"))
        if (mode != "co_large_protected_novel_small" or not replacement["passed"] or not replacement.get("deim_native")
                or not replacement.get("small_supplement") or replacement.get("retain_reference_small")
                or replacement["baseline"] != agreement["candidate"]):
            raise ValueError("Replacement validation must pass against the original agreement prediction")
        small = json.loads(args.small_supplement_predictions.read_text(encoding="utf-8"))
        if small.keys() != co.keys():
            raise ValueError("The small-box supplement must match Test1000 exactly")

    native = predict(SimpleNamespace(upstream=WORK / "external/DEIMv2", config=args.deim_config,
                                     checkpoint=args.deim_checkpoint, device="cuda:0", limit=None), "test")
    base = load_dual_members("test", "0")
    supplemented = combine_codetr(base, native, co, mode)
    if args.roi_predictions:
        supplemented = rescore_with_agreement(add_novel_boxes(supplemented, roi, small_only=False), native, co)
    if args.small_supplement_predictions:
        supplemented = add_novel_boxes(supplemented, small)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    ensemble.write_zip(supplemented, args.output)


if __name__ == "__main__":
    main()
