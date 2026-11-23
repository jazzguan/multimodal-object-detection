"""Compare a candidate against the fixed seven-member baseline.

Validation is based on the Train2000 holdout. The test command requires an
explicit choice of fusion mode, uses that frozen recipe, and writes one ZIP.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ensemble
from auto_pipeline import BASE_MEMBERS, load_members, scaled

SMALL_AREA = 0.0025
MODES = ("swap", "small-swap", "geometry65", "geometry75")
SLOT_MODES = ("swap", "small-swap", "large-swap")
BASELINE_MODE = "soft-suppression"


def scene_group(name: str) -> str:
    """Group frames using the source prefixes available in the file names."""
    first = name.split("_", 1)[0]
    return first[:3] if first.isdigit() and len(first) == 6 else first


def scene_folds(truth):
    groups = defaultdict(list)
    for name in truth:
        groups[scene_group(name)].append(name)
    halves = [[], []]
    for _, names in sorted(groups.items(), key=lambda item: (-len(item[1]), item[0])):
        min(halves, key=len).extend(names)
    return [{name: truth[name] for name in half} for half in halves]


def refine_boxes(reference, candidate, overlap):
    """Use at most one candidate per reference box and preserve its score."""
    output = {}
    for name, rows in reference.items():
        adjusted = [list(row) for row in rows]
        by_class = defaultdict(list)
        for index, row in enumerate(rows):
            by_class[int(row[0])].append(index)
        claimed = set()
        for proposed in sorted(candidate[name], key=lambda row: row[5], reverse=True):
            if proposed[5] < 0.05:
                break
            indices = [index for index in by_class[int(proposed[0])] if index not in claimed]
            if not indices:
                continue
            coordinates = np.asarray(proposed[1:5])
            affinities = ensemble.iou(coordinates, np.asarray([rows[index][1:5] for index in indices]))
            nearest = int(affinities.argmax())
            if affinities[nearest] < overlap:
                continue
            index = indices[nearest]
            adjusted[index][1:5] = (0.6 * np.asarray(rows[index][1:5]) + 0.4 * coordinates).tolist()
            claimed.add(index)
        output[name] = adjusted
    return output


def soft_suppress(reference):
    """Decay overlapping same-class detections while preserving their boxes."""
    output = {}
    for name, rows in reference.items():
        by_class = defaultdict(list)
        for row in rows:
            by_class[row[0]].append(row)
        adjusted = []
        for members in by_class.values():
            detections = np.asarray(members, dtype=float)
            remaining = np.arange(len(detections))
            while len(remaining):
                selected = int(np.argmax(detections[remaining, 5]))
                anchor = remaining[selected]
                remaining = np.delete(remaining, selected)
                adjusted.append(detections[anchor].tolist())
                overlap = ensemble.iou(detections[anchor, 1:5], detections[remaining, 1:5])
                detections[remaining, 5] *= np.exp(-np.maximum(overlap - 0.30, 0) ** 2 / 0.32)
        output[name] = sorted(adjusted, key=lambda row: -row[5])
    return output


def score(prediction, truth, halves):
    subsets = [truth, *halves]
    scores = [ensemble.average_precision({key: prediction[key] for key in subset}, subset)[0] for subset in subsets]
    return " ".join(f"{label}={value:.5f}" for label, value in zip(("val", "A", "B"), scores))


def is_small(box):
    x0, y0, x1, y1 = box
    return (x1 - x0) * (y1 - y0) <= SMALL_AREA


def use_small_boxes(original, replacement):
    return {
        name: [row for row in rows if not is_small(row[1:5])]
        + [row for row in replacement[name] if is_small(row[1:5])]
        for name, rows in original.items()
    }


def small_box_coverage(prediction, truth):
    """Count small GT boxes covered by any same-class prediction per IoU."""
    size = matched50 = matched75 = 0
    for name, classes in truth.items():
        by_class = defaultdict(list)
        for row in prediction[name]:
            by_class[int(row[0])].append(row[1:5])
        for cls, boxes in classes.items():
            candidates = np.asarray(by_class[cls])
            for box in boxes:
                if not is_small(box):
                    continue
                size += 1
                best = ensemble.iou(box, candidates).max(initial=0)
                matched50 += best >= 0.50
                matched75 += best >= 0.75
    return f"small@50={matched50}/{size} small@75={matched75}/{size}"


def build_prediction(args, base, reference, candidate, mode):
    if mode == BASELINE_MODE:
        return soft_suppress(reference)
    if mode in ("geometry65", "geometry75"):
        return refine_boxes(reference, candidate, 0.65 if mode == "geometry65" else 0.75)
    original, original_size = base[args.replace]
    replacement_weight = next(weight for tag, _, _, weight, _ in BASE_MEMBERS if tag == args.replace)
    replacement = scaled(candidate, replacement_weight)
    if mode == "small-swap":
        replacement = use_small_boxes(original, replacement)
    items = [replacement if tag == args.replace else prediction for tag, (prediction, _) in base.items()]
    print(f"replace {args.replace}@{original_size} with {args.candidate.name}@{args.imgsz}", flush=True)
    return ensemble.fuse(items, 0.75)


def evaluate_slot_replacements(args, split, candidate, edge_reference=None, validation_output=None,
                               replacement_26m=None, replacement_26m_mode="swap"):
    """Use the same official reference, slots and thresholds for new model families."""
    device = args.device.replace("cuda:", "")
    base = load_members(split, device)
    original, size = base["y11s1152"]
    updated = ensemble.predictions(args.reference_11m, split, size, device)
    base["y11s1152"] = (use_small_boxes(original, updated), size)
    if replacement_26m is not None:
        original, size = base["26m960"]
        replacement = ensemble.predictions(replacement_26m, split, size, device)
        if replacement_26m_mode == "large-swap":
            replacement = use_small_boxes(replacement, original)
        base["26m960"] = (replacement, size)
    if edge_reference is not None:
        edge_prediction, mode = edge_reference
        weight = next(weight for name, _, _, weight, _ in BASE_MEMBERS if name == "p2_960")
        edge_prediction = scaled(edge_prediction, weight)
        if mode == "large-swap":
            edge_prediction = use_small_boxes(edge_prediction, base["p2_960"][0])
        base["p2_960"] = (edge_prediction, 640)
    truth = ensemble.labels() if split == "val" else None
    if truth is not None:
        halves = scene_folds(truth)
        reference = ensemble.fuse([pred for pred, _ in base.values()], 0.75)
        print("baseline", score(reference, truth, halves), small_box_coverage(reference, truth), flush=True)
        print("single", score(candidate, truth, halves), small_box_coverage(candidate, truth), flush=True)

    slots = ("fr768",) if edge_reference is not None else ("fr768", "p2_960")
    for tag in [args.replace] if args.replace else slots:
        weight = next(weight for name, _, _, weight, _ in BASE_MEMBERS if name == tag)
        original = base[tag][0]
        replacement = scaled(candidate, weight)
        for mode in [args.mode] if args.mode else SLOT_MODES:
            prediction = replacement
            if mode == "small-swap":
                prediction = use_small_boxes(original, replacement)
            elif mode == "large-swap":
                prediction = use_small_boxes(replacement, original)
            fused = ensemble.fuse([prediction if name == tag else pred for name, (pred, _) in base.items()], 0.75)
            if truth is not None:
                print(tag, mode, score(fused, truth, halves), small_box_coverage(fused, truth), flush=True)
                if validation_output is not None:
                    with validation_output.open("x", encoding="utf-8") as output:
                        json.dump(fused, output, separators=(",", ":"))
            else:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                ensemble.write_zip(fused, args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--imgsz", type=int)
    parser.add_argument("--replace", choices=[item[0] for item in BASE_MEMBERS])
    parser.add_argument("--device", default="0")
    parser.add_argument("--mode", choices=(*MODES, BASELINE_MODE))
    parser.add_argument("--reference-11m", type=Path, help="Use the official 1152 small-box YOLO11m reference")
    parser.add_argument("--val-list", type=Path, help="Score only these images from the original holdout")
    parser.add_argument("--output", type=Path, help="Write a test submission for the specified mode")
    args = parser.parse_args()
    if args.mode != BASELINE_MODE and (args.candidate is None or not args.imgsz or not args.replace):
        parser.error("candidate modes require --candidate, --imgsz, and --replace")
    if args.output and (not args.mode or args.output.name != "results.zip"):
        parser.error("--output requires an explicit --mode and a file named results.zip")
    if args.output and args.output.exists():
        parser.error("output already exists")
    if args.output and args.val_list:
        parser.error("--val-list is only for validation")

    split = "test" if args.output else "val"
    base = load_members(split, args.device)
    if args.reference_11m:
        original, imgsz = base["y11s1152"]
        updated = ensemble.predictions(args.reference_11m, split, imgsz, args.device)
        base["y11s1152"] = (use_small_boxes(original, updated), imgsz)
        print("Reference: official YOLO11m 1152 small-box variant", flush=True)
    reference = ensemble.fuse([pred for pred, _ in base.values()], 0.75)
    candidate = None if args.mode == BASELINE_MODE else ensemble.predictions(args.candidate, split, args.imgsz, args.device)

    if args.output:
        prediction = build_prediction(args, base, reference, candidate, args.mode)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        ensemble.write_zip(prediction, args.output)
        return

    truth = ensemble.labels()
    if args.val_list:
        names = [Path(line).stem for line in args.val_list.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not names or len(set(names)) != len(names) or not set(names) <= truth.keys():
            parser.error("--val-list must contain distinct images from the original holdout")
        truth = {name: truth[name] for name in names}
    halves = scene_folds(truth)
    print("Val fold sizes:", [len(half) for half in halves], flush=True)
    print("baseline", score(reference, truth, halves), small_box_coverage(reference, truth), flush=True)
    if candidate is not None:
        print("single", score(candidate, truth, halves), small_box_coverage(candidate, truth), flush=True)
    for mode in [args.mode] if args.mode else MODES:
        prediction = build_prediction(args, base, reference, candidate, mode)
        print(mode, score(prediction, truth, halves), small_box_coverage(prediction, truth), flush=True)


if __name__ == "__main__":
    main()
