"""Refine fused small-box coordinates with a fixed local high-resolution RT-DETR pass."""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from PIL import Image, ImageOps
import torch
from transformers import RTDetrImageProcessor, RTDetrV2Config, RTDetrV2ForObjectDetection

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
WORK = ROOT / "work"

import ensemble
from competition import NAMES
from goal_candidate import SMALL_AREA, scene_folds, score, small_box_coverage


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest().upper()


def crop_window(row, width, height):
    x1, y1, x2, y2 = row[1] * width, row[2] * height, row[3] * width, row[4] * height
    center_x, center_y = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(64.0, 3.0 * max(x2 - x1, y2 - y1))
    left = min(max(0.0, center_x - side / 2), max(0.0, width - side))
    top = min(max(0.0, center_y - side / 2), max(0.0, height - side))
    right = min(float(width), left + side)
    bottom = min(float(height), top + side)
    left, top = max(0.0, right - side), max(0.0, bottom - side)
    return int(round(left)), int(round(top)), int(round(right)), int(round(bottom))


def overlap(box, boxes):
    left = np.maximum(box[0], boxes[:, 0])
    top = np.maximum(box[1], boxes[:, 1])
    right = np.minimum(box[2], boxes[:, 2])
    bottom = np.minimum(box[3], boxes[:, 3])
    intersection = np.maximum(0, right - left) * np.maximum(0, bottom - top)
    union = ((box[2] - box[0]) * (box[3] - box[1]) +
             (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]) - intersection)
    return intersection / np.maximum(union, 1e-12)


def refine_batch(image, entries, model, processor, device):
    crops = [image.crop(entry[1]) for entry in entries]
    inputs = processor(images=crops, return_tensors="pt").to(device)
    with torch.inference_mode():
        outputs = model(**inputs)
    sizes = torch.tensor([[crop.height, crop.width] for crop in crops], device=device)
    results = processor.post_process_object_detection(outputs, target_sizes=sizes, threshold=0.0)
    replacements = []
    for entry, result, crop in zip(entries, results, crops):
        row_index, window, original_row = entry
        cls = int(original_row[0])
        labels = result["labels"].cpu().numpy()
        scores = result["scores"].cpu().numpy()
        boxes = result["boxes"].cpu().numpy()
        valid = np.flatnonzero((labels == cls) & (scores >= 0.05))
        replacement = None
        best_iou = 0.0
        best_confidence = 0.0
        if len(valid):
            left, top, _, _ = window
            width, height = image.size
            original = np.array([
                original_row[1] * width - left, original_row[2] * height - top,
                original_row[3] * width - left, original_row[4] * height - top,
            ])
            ious = overlap(original, boxes[valid])
            best_position = int(np.argmax(ious))
            best_iou = float(ious[best_position])
            if best_iou >= 0.25:
                best_index = int(valid[best_position])
                best_confidence = float(scores[best_index])
                box = boxes[best_index]
                replacement = [
                    cls,
                    float(np.clip((box[0] + left) / width, 0, 1)),
                    float(np.clip((box[1] + top) / height, 0, 1)),
                    float(np.clip((box[2] + left) / width, 0, 1)),
                    float(np.clip((box[3] + top) / height, 0, 1)),
                    original_row[5],
                ]
        replacements.append((row_index, replacement, best_iou, best_confidence))
    return replacements


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=WORK / "audit-51965-640.json")
    parser.add_argument("--checkpoint", type=Path, default=WORK / "runs" / "rtdetr-goal-rgb896-e5init-v1" / "best.pt")
    parser.add_argument("--output", type=Path, default=WORK / "audit-small-crop-refine896-v1.json")
    parser.add_argument("--summary", type=Path, default=WORK / "audit-small-crop-refine896-v1.summary.json")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1 or args.batch_size < 1:
        parser.error("Limit and batch size must be positive")
    if args.output.exists() or args.summary.exists():
        parser.error("Output and summary must be new paths")

    source = json.loads(args.source.read_text(encoding="utf-8"))
    paths = {path.stem: path for path in ensemble.files("val")}
    names = list(source)[:args.limit]
    config = RTDetrV2Config.from_pretrained(
        WORK / "external" / "rtdetr-v2-r18", local_files_only=True,
        id2label=dict(enumerate(NAMES)), label2id={name: index for index, name in enumerate(NAMES)},
        num_labels=len(NAMES),
    )
    model = RTDetrV2ForObjectDetection(config)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"], strict=True)
    device = torch.device(args.device)
    model = model.to(device).eval()
    processor = RTDetrImageProcessor.from_pretrained(
        WORK / "external" / "rtdetr-v2-r18", local_files_only=True,
        size={"height": 896, "width": 896},
    )
    refined = {}
    small_count = replaced_count = 0
    matched_ious = []
    started = perf_counter()
    for image_index, name in enumerate(names, 1):
        with Image.open(paths[name]) as source_image:
            image = ImageOps.exif_transpose(source_image).convert("RGB")
        rows = source[name]
        output_rows = deepcopy(rows)
        entries = [(index, crop_window(row, *image.size), row) for index, row in enumerate(rows)
                   if (row[3] - row[1]) * (row[4] - row[2]) <= SMALL_AREA]
        small_count += len(entries)
        for start in range(0, len(entries), args.batch_size):
            replacements = refine_batch(image, entries[start:start + args.batch_size], model, processor, device)
            for row_index, replacement, best_iou, confidence in replacements:
                if replacement is not None:
                    output_rows[row_index] = replacement
                    replaced_count += 1
                    matched_ious.append(best_iou)
        refined[name] = output_rows
        if image_index == 1 or image_index % 10 == 0 or image_index == len(names):
            print(f"images={image_index}/{len(names)} small={small_count} replaced={replaced_count} "
                  f"elapsed_s={perf_counter() - started:.1f}", flush=True)

    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(refined, separators=(",", ":")), encoding="utf-8")
    temporary.replace(args.output)
    truth_all = ensemble.labels()
    truth = {name: truth_all[name] for name in names}
    baseline_subset = {name: source[name] for name in names}
    baseline_ap = ensemble.average_precision(baseline_subset, truth)[0]
    refined_ap = ensemble.average_precision(refined, truth)[0]
    summary = {
        "run_id": "small-crop-refine896-v1",
        "source": str(args.source), "source_sha256": sha256(args.source),
        "checkpoint": str(args.checkpoint), "checkpoint_sha256": sha256(args.checkpoint),
        "imgsz": 896, "context": "square side=max(64,3*max(box_width,box_height))",
        "candidate_rule": "same class, confidence>=0.05, maximum source IoU>=0.25; otherwise keep source",
        "preserve": "source class, score, ordering, non-small boxes and fusion members/weights/thresholds",
        "images": len(names), "small_predictions": small_count, "replaced": replaced_count,
        "mean_source_candidate_iou_when_replaced": float(np.mean(matched_ious)) if matched_ious else None,
        "baseline_map": baseline_ap, "refined_map": refined_ap, "delta_map": refined_ap - baseline_ap,
        "baseline_coverage": small_box_coverage(baseline_subset, truth),
        "refined_coverage": small_box_coverage(refined, truth),
        "elapsed_seconds": perf_counter() - started,
        "test_inference_performed": False,
    }
    if args.limit is None:
        assert abs(baseline_ap - 0.51965) < 5e-6, f"Reference drift: {baseline_ap}"
        halves = scene_folds(truth_all)
        baseline_halves = [ensemble.average_precision({key: source[key] for key in subset}, subset)[0]
                           for subset in halves]
        refined_halves = [ensemble.average_precision({key: refined[key] for key in subset}, subset)[0]
                          for subset in halves]
        summary.update({"baseline_A": baseline_halves[0], "baseline_B": baseline_halves[1],
                        "refined_A": refined_halves[0], "refined_B": refined_halves[1],
                        "delta_A": refined_halves[0] - baseline_halves[0],
                        "delta_B": refined_halves[1] - baseline_halves[1]})
        print("baseline", score(source, truth_all, halves), summary["baseline_coverage"], flush=True)
        print("crop_refined", score(refined, truth_all, halves), summary["refined_coverage"], flush=True)
    else:
        print(f"smoke baseline={baseline_ap:.5f} refined={refined_ap:.5f} images={len(names)}", flush=True)
    args.summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
