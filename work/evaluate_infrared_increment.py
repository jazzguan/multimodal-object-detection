"""Measure the value of additional detections on the current Co-DETR ensemble."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageStat

from evaluate_codetr_candidate import WORK, can_cover_small, ensemble, scene_folds, small75
from goal_candidate import is_small, refine_boxes


def add_novel_boxes(reference, predictions, *, small_only=True):
    output = {}
    for name, rows in reference.items():
        protected = [row for row in rows if can_cover_small(row)]
        unprotected = [row for row in rows if not can_cover_small(row)]
        additions = []
        for row in predictions[name]:
            if small_only and not is_small(row[1:5]):
                continue
            same_class = np.asarray([r[1:5] for r in (*rows, *additions) if r[0] == row[0]])
            if not len(same_class) or ensemble.iou(np.asarray(row[1:5]), same_class).max() < 0.75:
                additions.append([*row[:5], row[5] * 0.7 / 7])
        ranked = sorted([*unprotected, *additions], key=lambda row: -row[5])
        output[name] = sorted([*protected, *ranked[:100 - len(protected)]], key=lambda row: -row[5])
    return output


def low_light_boxes(predictions, image_paths):
    """Keep small boxes whose local RGB context has mean luminance below 64/255."""
    result = {}
    for name, rows in predictions.items():
        with Image.open(image_paths[name]) as image:
            luminance = image.convert("L")
        width, height = luminance.size
        result[name] = []
        for row in rows:
            if not is_small(row[1:5]):
                continue
            x1, y1, x2, y2 = row[1:5]
            # Sample two box widths and heights of context around the prediction.
            dx, dy = (x2 - x1) / 2, (y2 - y1) / 2
            left = max(0, int(np.floor((x1 - dx) * width)))
            top = max(0, int(np.floor((y1 - dy) * height)))
            right = min(width, int(np.ceil((x2 + dx) * width)))
            bottom = min(height, int(np.ceil((y2 + dy) * height)))
            if right > left and bottom > top and ImageStat.Stat(luminance.crop((left, top, right, bottom))).mean[0] < 64:
                result[name].append(row)
    return result


def refine_small_people(reference, predictions):
    def targeted(row):
        return row[0] == 0 and can_cover_small(row)

    person_rows = {name: [row for row in rows if targeted(row)] for name, rows in reference.items()}
    person_predictions = {name: [row for row in rows if targeted(row)] for name, rows in predictions.items()}
    refined = refine_boxes(person_rows, person_predictions, 0.65)
    output = {}
    for name, rows in reference.items():
        person = iter(refined[name])
        output[name] = [next(person) if targeted(row) else row for row in rows]
    return output


def rescore_with_agreement(predictions, rgb, codetr):
    """Raise confidence only when both independent detector families agree."""
    output = {}
    for name, rows in predictions.items():
        sources = [np.asarray(source[name], dtype=float).reshape(-1, 6) for source in (rgb, codetr)]
        adjusted = []
        for row in rows:
            quality = []
            for source in sources:
                same = source[source[:, 0] == row[0]]
                overlaps = ensemble.iou(np.asarray(row[1:5]), same[:, 1:5])
                quality.append((overlaps * same[:, 5] * (overlaps >= 0.75)).max(initial=0))
            score = row[5]
            if min(quality) > 0:
                score += score * (1 - score) * float(np.sqrt(quality[0] * quality[1]))
            adjusted.append([*row[:5], score])
        output[name] = sorted(adjusted, key=lambda row: -row[5])
    return output


def discount_class_conflicts(predictions, rgb, codetr):
    """Lower confidence if both sources favor the same other class at IoU >= 0.85."""
    output = {}
    for name, rows in predictions.items():
        sources = [np.asarray(source[name], dtype=float).reshape(-1, 6) for source in (rgb, codetr)]
        adjusted = []
        for row in rows:
            support = []
            box = np.asarray(row[1:5])
            for source in sources:
                strong = ensemble.iou(box, source[:, 1:5]) >= 0.85
                by_class = {}
                for detection in source[strong]:
                    label, score = int(detection[0]), float(detection[5])
                    by_class[label] = max(by_class.get(label, 0), score)
                support.append(by_class)
            common = support[0].keys() & support[1].keys()
            confidence = {label: np.sqrt(support[0][label] * support[1][label]) for label in common}
            same = confidence.pop(int(row[0]), 0)
            alternative = max(confidence.values(), default=0)
            adjusted.append([*row[:5], row[5] * (1 - max(0, alternative - same))])
        output[name] = sorted(adjusted, key=lambda row: -row[5])
    return output


def main():
    from evaluate_small_medoid import metrics

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--source", choices=("infrared", "infrared-low-light", "atss", "roi", "roi-consensus",
                                            "salience", "cascade", "relative-person", "class-conflict"),
                        default="infrared")
    parser.add_argument("--reference", type=Path,
                        default=WORK / "candidates" / "COSWIN-E8-PROTECTED-53386",
                        help="Candidate directory containing the reference manifest")
    parser.add_argument("--small-only", action="store_true", help="Only admit new small boxes")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("The output already exists")
    manifest = json.loads((args.reference / "candidate-manifest.json").read_text(encoding="utf-8"))
    reference = json.loads(Path(manifest["validation_predictions"]).read_text(encoding="utf-8"))
    predictions = json.loads(args.predictions.read_text(encoding="utf-8"))
    truth = ensemble.labels()
    if len(truth) != 400 or reference.keys() != truth.keys() or predictions.keys() != truth.keys():
        raise ValueError("Prediction sets must match the official validation split")
    folds = scene_folds(truth)

    def scores(rows):
        return {**metrics(rows, truth, folds), "small75": small75(rows, truth)}

    baseline = scores(reference)
    expected = manifest["validation"]
    if any(abs(baseline[key] - expected[key]) > 1e-9 for key in ("val", "A", "B", "small75")):
        raise ValueError("The reference candidate did not reproduce")
    if args.source == "infrared-low-light":
        images = {path.stem: path for path in ensemble.files("val")}
        dark_predictions = low_light_boxes(predictions, images)
    if args.source == "relative-person":
        fused = refine_small_people(reference, predictions)
    elif args.source == "infrared-low-light":
        fused = add_novel_boxes(reference, dark_predictions)
    elif args.source == "class-conflict":
        rgb = json.loads((WORK / "deimv2-l-896-e8-goal-v2/epoch8-native.val.json").read_text(encoding="utf-8"))
        if rgb.keys() != reference.keys():
            raise ValueError("RGB predictions must match the validation reference")
        fused = discount_class_conflicts(reference, rgb, predictions)
    else:
        fused = add_novel_boxes(reference, predictions, small_only=args.small_only or args.source == "infrared")
    if args.source == "roi-consensus":
        rgb = json.loads((WORK / "deimv2-l-896-e8-goal-v2/epoch8-native.val.json").read_text(encoding="utf-8"))
        codetr = json.loads((WORK / "codetr-swint3x-896-e8-v1/epoch8.val.json").read_text(encoding="utf-8"))
        control = scores(fused)
        fused = rescore_with_agreement(fused, rgb, codetr)
    candidate = scores(fused)
    small_delta = candidate["small75"] - baseline["small75"]
    stable_small = small_delta >= 0 if args.source == "class-conflict" else small_delta > 0
    passed = (candidate["val"] >= baseline["val"] + 0.002 and candidate["A"] >= baseline["A"]
              and candidate["B"] >= baseline["B"] and stable_small)
    summary = dict(reference=baseline, candidate=candidate, passed=passed)
    if args.small_only:
        summary["small_only"] = True
    if args.source == "infrared-low-light":
        summary["low_light"] = {
            "images_with_eligible_boxes": sum(bool(rows) for rows in dark_predictions.values()),
            "eligible_boxes_before_deduplication": sum(map(len, dark_predictions.values())),
            "images_with_changed_predictions": sum(fused[name] != reference[name] for name in reference),
        }
    if args.source == "roi-consensus":
        summary["before_rescoring"] = control
    summary[args.source] = str(args.predictions)
    if passed:
        path = args.output.with_suffix(".val.json")
        with path.open("x", encoding="utf-8") as handle:
            json.dump(fused, handle, separators=(",", ":"))
        summary["predictions"] = str(path)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
