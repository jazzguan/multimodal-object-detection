"""Compare Co-DETR checkpoints in the locked 0.555 fusion recipe."""

import argparse
import json
from pathlib import Path

from evaluate_codetr_candidate import WORK, ensemble, load_dual_members, scene_folds, small75
from evaluate_infrared_increment import add_novel_boxes
from evaluate_small_medoid import metrics
from package_codetr_supplement import agreement_prediction, keep_reference_small


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", type=Path)
    parser.add_argument("roi", type=Path)
    deim_choice = parser.add_mutually_exclusive_group()
    deim_choice.add_argument("--deim-native", type=Path, help="Replace the DEIM checkpoint in all of its roles")
    deim_choice.add_argument("--deim-medium", type=Path, help="Use this DEIM export for the medium and large fusion slot")
    parser.add_argument("--retain-reference-small", action="store_true",
                        help="Keep small boxes and their scores from the full reference ensemble")
    parser.add_argument("--small-supplement", type=Path, help="Add only novel small boxes from this detector")
    parser.add_argument("--reference-manifest", type=Path,
                        default=WORK / "candidates/COSWIN-AGREE-53790/candidate-manifest.json",
                        help="Reference recipe and its locked validation predictions")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path")
    if args.retain_reference_small and not args.deim_native:
        parser.error("Small-box retention requires an alternate DEIM export")

    truth = ensemble.labels()
    folds = scene_folds(truth)
    control = read_json(args.reference_manifest)
    reference = read_json(Path(control["validation_predictions"]))
    native_path = args.deim_native or WORK / "deimv2-l-896-e8-goal-v2/epoch8-native.val.json"
    native = read_json(native_path)
    query, roi = read_json(args.query), read_json(args.roi)
    medium_native = read_json(args.deim_medium) if args.deim_medium else None
    sources = (reference, native, query, roi) if medium_native is None else (reference, native, query, roi, medium_native)
    if len(truth) != 400 or any(predictions.keys() != truth.keys() for predictions in sources):
        raise ValueError("All inputs must match the locked validation images")

    base = load_dual_members("val", "cpu")
    candidate = agreement_prediction(base, native, query, roi, medium_native=medium_native)
    if args.retain_reference_small:
        candidate = keep_reference_small(reference, candidate)
    if args.small_supplement:
        supplement = read_json(args.small_supplement)
        if supplement.keys() != truth.keys():
            raise ValueError("The small-box supplement must cover the fixed validation images")
        candidate = add_novel_boxes(candidate, supplement)

    baseline = control["validation"]
    result = {**metrics(candidate, truth, folds), "small75": small75(candidate, truth)}
    small_delta = result["small75"] - baseline["small75"]
    stable_small = small_delta >= 0 if args.retain_reference_small else small_delta > 0
    passed = (result["val"] >= baseline["val"] + 0.002 and result["A"] >= baseline["A"]
              and result["B"] >= baseline["B"] and stable_small)
    report = {
        "baseline": baseline,
        "candidate": result,
        "matches_baseline_predictions": candidate == reference,
        "query": str(args.query),
        "roi": str(args.roi),
        "reference_manifest": str(args.reference_manifest),
        "passed": passed,
    }
    if args.deim_medium:
        report["deim_medium"] = str(args.deim_medium)
    if args.deim_native:
        report["deim_native"] = str(args.deim_native)
    if args.retain_reference_small:
        report["retain_reference_small"] = True
    if args.small_supplement:
        report["small_supplement"] = str(args.small_supplement)
    if passed:
        output = args.output.with_suffix(".val.json")
        with output.open("x", encoding="utf-8") as handle:
            json.dump(candidate, handle, separators=(",", ":"))
        report["predictions"] = str(output)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
