"""Evaluate one Co-DETR member whose three trained heads vote internally."""

import argparse
import json
from pathlib import Path

from evaluate_codetr_candidate import BASE_MEMBERS, WORK, load_dual_members, outer, protect_small, scaled, small75
from evaluate_small_medoid import metrics
from goal_candidate import is_small, scene_folds
import ensemble


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def consensus(query, atss, roi, base, deim, reference):
    if any(rows.keys() != reference.keys() for rows in (query, atss, roi, deim)):
        raise ValueError("All prediction sources must cover the same images")
    weight = next(weight for tag, _, _, weight, _ in BASE_MEMBERS if tag == "p2_960")
    grouped = scaled(ensemble.fuse([query, atss, roi], 0.75), weight)
    medium_large = {name: [row for row in rows if not is_small(row[1:5])] for name, rows in grouped.items()}
    supplemented = outer(base, deim, scaled(deim, weight), extra=medium_large)
    return protect_small(reference, supplemented, grouped)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--deim-1024", type=Path, help="Replace just DEIM medium/large with the trained 1024 branch")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("The output already exists")
    model = WORK / "codetr-swint3x-896-e8-v1"
    manifest = read(WORK / "candidates/COSWIN-E8-PROTECTED-53386/candidate-manifest.json")
    reference = read(Path(manifest["validation_predictions"]))
    truth = ensemble.labels()
    if len(truth) != 400 or reference.keys() != truth.keys():
        raise ValueError("The reference must match the fixed 400-image split")
    folds = scene_folds(truth)

    def score(rows):
        return {**metrics(rows, truth, folds), "small75": small75(rows, truth)}

    baseline = score(reference)
    if any(abs(baseline[key] - manifest["validation"][key]) > 1e-9 for key in ("val", "A", "B", "small75")):
        raise ValueError("The official-best validation control did not reproduce")
    query = read(model / "epoch8.val.json")
    deim = read(WORK / "deimv2-l-896-e8-goal-v2/epoch8-native.val.json")
    base = load_dual_members("val", "cpu")
    if args.deim_1024:
        alternative = read(args.deim_1024)
        if alternative.keys() != truth.keys():
            raise ValueError("The 1024 branch must cover the same 400 images")
        weight = next(weight for tag, _, _, weight, _ in BASE_MEMBERS if tag == "p2_960")
        extra = {name: [row for row in rows if not is_small(row[1:5])]
                 for name, rows in scaled(query, weight).items()}
        alternative = scaled(alternative, weight)
        supplemented = outer(base, deim, alternative, extra=extra)
        fused = protect_small(reference, supplemented, alternative)
    else:
        fused = consensus(query, read(model / "epoch8-atss.val.json"), read(model / "epoch8-roi.val.json"),
                          base, deim, reference)
    candidate = score(fused)
    passed = (candidate["val"] >= baseline["val"] + 0.002 and candidate["A"] >= baseline["A"]
              and candidate["B"] >= baseline["B"] and candidate["small75"] > baseline["small75"])
    report = dict(reference=baseline, candidate=candidate, passed=passed,
                  deim_1024=str(args.deim_1024) if args.deim_1024 else None)
    if passed:
        path = args.output.with_suffix(".val.json")
        with path.open("x", encoding="utf-8") as handle:
            json.dump(fused, handle, separators=(",", ":"))
        report["predictions"] = str(path)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
