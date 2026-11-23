"""Offline checkpoint ensemble, tuned only on the official training split."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "baseline"))
os.environ["MMD_LABEL_DIR"] = "labels_clean"
os.environ["YOLO_AUTOINSTALL"] = "False"

from ultralytics import YOLO  # noqa: E402

from competition import NAMES, TEST_ROOT, TRAIN_ROOT, WORK, checked_pairs, verify_archive  # noqa: E402


def files(split: str) -> list[Path]:
    if split == "val":
        return [Path(x) for x in (WORK / "splits" / "val.txt").read_text(encoding="utf-8").splitlines() if x]
    return checked_pairs(TEST_ROOT)


def predictions(weights: Path, split: str, imgsz: int, device: str, *, faster_rcnn: bool = False) -> dict[str, list[list[float]]]:
    cache_dir = WORK / "ensemble_cache"
    cache_dir.mkdir(exist_ok=True)
    identity = f"{weights.resolve()}:{weights.stat().st_size}:{weights.stat().st_mtime_ns}:{split}:{imgsz}"
    if faster_rcnn:
        identity += ":faster_rcnn"
    key = hashlib.sha256(identity.encode()).hexdigest()[:16]
    cache = cache_dir / f"{key}.json"
    if cache.exists():
        print("Loaded", cache, flush=True)
        return json.loads(cache.read_text(encoding="utf-8"))
    paths = files(split)
    if faster_rcnn:
        from train_faster_rcnn import predict_checkpoint

        data = predict_checkpoint(weights, split, imgsz, device)
        if set(data) != {p.stem for p in paths}:
            raise RuntimeError("Faster R-CNN predictions do not match the requested image set")
        cache.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
        return data
    model = YOLO(str(weights))
    results = model.predict(
        source=[str(p) for p in paths], stream=True, imgsz=imgsz, batch=1,
        device=device, conf=0.001, iou=0.65, max_det=100, verbose=False,
    )
    data: dict[str, list[list[float]]] = {}
    for i, result in enumerate(results, 1):
        boxes = result.boxes
        if boxes is None or not len(boxes):
            data[Path(result.path).stem] = []
        else:
            coords = boxes.xyxyn.cpu().numpy()
            clss = boxes.cls.cpu().numpy().astype(int)
            confs = boxes.conf.cpu().numpy()
            data[Path(result.path).stem] = [
                [int(c), *[float(x) for x in np.clip(xyxy, 0, 1)], float(p)]
                for c, xyxy, p in zip(clss, coords, confs)
            ]
        if i % 100 == 0:
            print(f"{weights.name}: {i}/{len(paths)}", flush=True)
    if set(data) != {p.stem for p in paths}:
        raise RuntimeError("Prediction cache has missing or duplicate images")
    cache.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    print("Saved", cache, flush=True)
    return data


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if not len(b):
        return np.empty(0)
    xy1 = np.maximum(a[:2], b[:, :2])
    xy2 = np.minimum(a[2:], b[:, 2:])
    wh = np.maximum(xy2 - xy1, 0)
    inter = wh[:, 0] * wh[:, 1]
    area_a = max(float((a[2] - a[0]) * (a[3] - a[1])), 0)
    area_b = np.maximum((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]), 0)
    return inter / np.maximum(area_a + area_b - inter, 1e-12)


def fuse(models: list[dict[str, list[list[float]]]], threshold: float) -> dict[str, list[list[float]]]:
    output: dict[str, list[list[float]]] = {}
    for name in models[0]:
        by_class: dict[int, list[list[float]]] = defaultdict(list)
        for model in models:
            for row in model[name]:
                if row[5] >= 0.001:
                    by_class[int(row[0])].append(row)
        merged: list[list[float]] = []
        for cls, boxes in by_class.items():
            boxes.sort(key=lambda x: x[5], reverse=True)
            clusters: list[dict] = []
            for row in boxes:
                box = np.array(row[1:5], dtype=float)
                score = float(row[5])
                if clusters:
                    overlaps = iou(box, np.stack([x["box"] for x in clusters]))
                    best = int(np.argmax(overlaps))
                else:
                    best = -1
                if best >= 0 and overlaps[best] >= threshold:
                    cluster = clusters[best]
                    cluster["weighted"] += box * score
                    cluster["score_sum"] += score
                    cluster["box"] = cluster["weighted"] / cluster["score_sum"]
                else:
                    clusters.append({"weighted": box * score, "score_sum": score, "box": box})
            for cluster in clusters:
                fused_score = min(1.0, cluster["score_sum"] / len(models))
                merged.append([cls, *cluster["box"].tolist(), fused_score])
        merged.sort(key=lambda x: x[5], reverse=True)
        output[name] = merged[:100]
    return output


def labels() -> dict[str, dict[int, np.ndarray]]:
    out: dict[str, dict[int, np.ndarray]] = {}
    for path in files("val"):
        by_class: dict[int, list[list[float]]] = defaultdict(list)
        text = (TRAIN_ROOT / "labels_clean" / (path.stem + ".txt")).read_text(encoding="utf-8")
        for line in text.splitlines():
            c, x, y, w, h = map(float, line.split())
            by_class[int(c)].append([x - w / 2, y - h / 2, x + w / 2, y + h / 2])
        out[path.stem] = {c: np.array(rows) for c, rows in by_class.items()}
    return out


def average_precision(pred: dict[str, list[list[float]]], gt: dict[str, dict[int, np.ndarray]], thresholds: np.ndarray | None = None) -> tuple[float, list[float]]:
    per_class = []
    for cls in range(len(NAMES)):
        truth = {name: classes[cls] for name, classes in gt.items() if cls in classes}
        n_gt = sum(len(x) for x in truth.values())
        ranked = sorted(
            [(float(row[5]), name, np.array(row[1:5])) for name, rows in pred.items() for row in rows if int(row[0]) == cls],
            key=lambda x: x[0], reverse=True,
        )
        if not n_gt:
            per_class.append(float("nan"))
            continue
        thresholds = np.arange(0.5, 0.96, 0.05) if thresholds is None else np.asarray(thresholds, dtype=float)
        aps = []
        for threshold in thresholds:
            matched = {name: np.zeros(len(boxes), dtype=bool) for name, boxes in truth.items()}
            tp = np.zeros(len(ranked), dtype=float)
            for i, (_, name, box) in enumerate(ranked):
                if name not in truth:
                    continue
                overlaps = iou(box, truth[name])
                overlaps[matched[name]] = -1
                best = int(np.argmax(overlaps))
                if overlaps[best] >= threshold:
                    tp[i] = 1
                    matched[name][best] = True
            tp_sum = np.cumsum(tp)
            fp_sum = np.cumsum(1 - tp)
            recall = tp_sum / n_gt
            precision = tp_sum / np.maximum(tp_sum + fp_sum, 1)
            # COCO-style 101-point interpolation: at each recall target use
            # the best precision at or above that recall. Duplicate recall
            # values occur for false positives and must not be passed to
            # np.interp, where the resulting curve is undefined.
            envelope = np.maximum.accumulate(precision[::-1])[::-1]
            indices = np.searchsorted(recall, np.linspace(0, 1, 101), side="left")
            interpolated = np.zeros(101, dtype=float)
            valid = indices < len(envelope)
            interpolated[valid] = envelope[indices[valid]]
            aps.append(float(interpolated.mean()))
        per_class.append(float(np.mean(aps)))
    return float(np.nanmean(per_class)), per_class


def write_zip(pred: dict[str, list[list[float]]], archive: Path | None = None) -> None:
    if set(pred) != {p.stem for p in files("test")}:
        raise ValueError("Test prediction names do not match official images")
    out_dir = archive.with_suffix("") if archive is not None else WORK / "ensemble_results"
    archive = archive if archive is not None else WORK / "results.zip"
    out_dir.mkdir(exist_ok=True)
    for name, rows in pred.items():
        lines = []
        for cls, x1, y1, x2, y2, confidence in rows:
            if not (0 <= cls < len(NAMES) and 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1 and math.isfinite(confidence)):
                continue
            lines.append(f"{int(cls)} {(x1 + x2) / 2:.8f} {(y1 + y2) / 2:.8f} {x2 - x1:.8f} {y2 - y1:.8f} {confidence:.8f}\n")
        (out_dir / f"{name}.txt").write_text("".join(lines), encoding="utf-8")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zipfile_obj:
        for name in sorted(pred):
            path = out_dir / f"{name}.txt"
            zipfile_obj.write(path, path.name)
    verify_archive(archive, set(pred))
    print("Wrote", archive, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=["val", "test"])
    p.add_argument("weights", nargs="+", type=Path)
    p.add_argument("--faster-rcnn", action="append", default=[], type=Path, help="Add a Faster R-CNN checkpoint")
    p.add_argument("--faster-rcnn-imgsz", type=int, help="Override inference resolution for Faster R-CNN")
    p.add_argument("--aux-yolo", type=Path, help="Add an auxiliary YOLO checkpoint with a separate resolution and weight")
    p.add_argument("--aux-yolo-imgsz", type=int)
    p.add_argument("--aux-yolo-weight", type=float, default=1.0)
    p.add_argument(
        "--extra-yolo",
        action="append",
        default=[],
        metavar="PATH[:IMGSZ[:WEIGHT]]",
        help="Add further YOLO checkpoints, e.g. work/best.pt:960:1.0 (repeatable)",
    )
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--device", default="cpu")
    p.add_argument("--iou", type=float, default=0.55)
    p.add_argument("--top-two", action="store_true", help="In validation, fuse the two best single models")
    p.add_argument("--output", type=Path, help="Write test predictions to a separate ZIP file")
    args = p.parse_args()
    all_weights = args.weights + args.faster_rcnn
    if args.aux_yolo is not None:
        all_weights.append(args.aux_yolo)
    if args.faster_rcnn_imgsz is not None and (not args.faster_rcnn or args.faster_rcnn_imgsz <= 0):
        p.error("--faster-rcnn-imgsz requires a Faster R-CNN checkpoint and a positive image size")
    if args.aux_yolo_imgsz is not None and (args.aux_yolo is None or args.aux_yolo_imgsz <= 0):
        p.error("--aux-yolo-imgsz requires an auxiliary checkpoint and a positive image size")
    if not 0 < args.aux_yolo_weight <= 1 or (args.aux_yolo is None and args.aux_yolo_weight != 1):
        p.error("--aux-yolo-weight requires an auxiliary checkpoint and a value in (0, 1]")
    if args.top_two and (args.split != "val" or len(all_weights) < 2):
        p.error("--top-two requires validation with at least two checkpoints")
    if args.output is not None and (args.split != "test" or args.output.suffix.lower() != ".zip"):
        p.error("--output requires test mode and a .zip path")
    models = [predictions(w, args.split, args.imgsz, args.device) for w in args.weights]
    faster_rcnn_size = args.faster_rcnn_imgsz or args.imgsz
    models.extend(predictions(w, args.split, faster_rcnn_size, args.device, faster_rcnn=True) for w in args.faster_rcnn)
    if args.aux_yolo is not None:
        aux = predictions(args.aux_yolo, args.split, args.aux_yolo_imgsz or args.imgsz, args.device)
        models.append({name: [[*row[:5], row[5] * args.aux_yolo_weight] for row in boxes] for name, boxes in aux.items()})
    for spec in args.extra_yolo:
        parts = spec.split(":")
        path = Path(parts[0])
        size = int(parts[1]) if len(parts) > 1 and parts[1] else args.imgsz
        weight = float(parts[2]) if len(parts) > 2 and parts[2] else 1.0
        extra = predictions(path, args.split, size, args.device)
        models.append({name: [[*row[:5], row[5] * weight] for row in boxes] for name, boxes in extra.items()})
        all_weights.append(path)
    if args.split == "val":
        truth = labels()
        scores = []
        for path, model in zip(all_weights, models):
            mean_ap, class_aps = average_precision(model, truth)
            scores.append(mean_ap)
            print(path, mean_ap, list(zip(NAMES, np.round(class_aps, 3))), flush=True)
        if args.top_two:
            top_indices = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:2]
            print("Fusing", *(all_weights[i] for i in top_indices), flush=True)
            models = [models[i] for i in top_indices]
        for threshold in dict.fromkeys((0.45, 0.55, 0.65, args.iou)):
            mean_ap, class_aps = average_precision(fuse(models, threshold), truth)
            print("ensemble", threshold, mean_ap, list(zip(NAMES, np.round(class_aps, 3))), flush=True)
    else:
        write_zip(fuse(models, args.iou), args.output)
