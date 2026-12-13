"""COCO-style mAP for normalized competition-format boxes."""

import numpy as np


_IOUS = np.arange(50, 100, 5) / 100
_RECALL = np.arange(101) / 100


def _rows(values, columns):
    if hasattr(values, "detach"):
        values = values.detach().cpu().double().numpy()
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return np.empty((0, columns), dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != columns:
        raise ValueError(f"Expected an (N, {columns}) array, got {values.shape}")
    return values


def _valid_rows(rows, num_classes):
    labels = rows[:, 0]
    return (
        np.isfinite(rows).all(axis=1)
        & (labels == np.floor(labels))
        & (labels >= 0)
        & (labels < num_classes)
        & (rows[:, 1:] >= 0).all(axis=1)
        & (rows[:, 1:] <= 1).all(axis=1)
        & (rows[:, 3:5] > 0).all(axis=1)
    )


def _corners(rows):
    half_size = rows[:, 3:5] / 2
    return np.concatenate((rows[:, 1:3] - half_size, rows[:, 1:3] + half_size), axis=1)


def _match(pred, gt):
    """Greedily assign predictions (already score-sorted) at each IoU threshold."""
    hits = np.zeros((len(pred), len(_IOUS)), dtype=bool)
    if len(gt) == 0 or len(pred) == 0:
        return hits

    a = _corners(pred)
    b = _corners(gt)
    lo = np.maximum(a[:, None, :2], b[None, :, :2])
    hi = np.minimum(a[:, None, 2:], b[None, :, 2:])
    intersection = (hi - lo).clip(min=0).prod(axis=2)
    areas_a = (a[:, 2:] - a[:, :2]).prod(axis=1)
    areas_b = (b[:, 2:] - b[:, :2]).prod(axis=1)
    union = areas_a[:, None] + areas_b[None, :] - intersection
    ious = np.divide(intersection, union, out=np.zeros_like(union), where=union > 0)

    used = np.zeros((len(_IOUS), len(gt)), dtype=bool)
    levels = np.arange(len(_IOUS))
    for index, overlap in enumerate(ious):
        if overlap.max() < _IOUS[0]:
            continue
        available = np.where(used, -1, overlap)
        best = available.argmax(axis=1)
        matched = available[levels, best] >= _IOUS
        hits[index] = matched
        used[levels[matched], best[matched]] = True
    return hits


def _average_precision(hits, num_gt):
    tp = hits.cumsum(axis=0)
    precision = tp / np.arange(1, len(tp) + 1)[:, None]
    envelope = np.maximum.accumulate(precision[::-1], axis=0)[::-1]
    ap = np.zeros(len(_IOUS))
    for level in range(len(_IOUS)):
        recall = tp[:, level] / num_gt
        indices = recall.searchsorted(_RECALL)
        reached = indices < len(recall)
        ap[level] = envelope[indices[reached], level].sum() / len(_RECALL)
    return ap


def evaluate_map(predictions, targets, num_classes=12):
    """Return mAP50 and mAP50–95 as fractions, with equal weight per class with GT.

    Supply one (N, 6) prediction array and one (M, 5) target array per image,
    in the order class, cx, cy, width, height[, confidence]. The metric keeps
    up to 100 valid detections per image. An entirely empty GT set scores 0.
    """
    counts = np.zeros(num_classes, dtype=int)
    scores = [[] for _ in range(num_classes)]
    matches = [[] for _ in range(num_classes)]

    for pred, gt in zip(predictions, targets, strict=True):
        pred = _rows(pred, 6)
        gt = _rows(gt, 5)
        if not _valid_rows(gt, num_classes).all():
            raise ValueError("Ground truth contains an invalid class or normalized box")
        pred = pred[_valid_rows(pred, num_classes)]
        order = np.argsort(-pred[:, 5], kind="stable")[:100]
        pred = pred[order]
        counts += np.bincount(gt[:, 0].astype(int), minlength=num_classes)
        for label in np.unique(pred[:, 0]).astype(int):
            det = pred[pred[:, 0] == label]
            scores[label].append(det[:, 5])
            matches[label].append(_match(det, gt[gt[:, 0] == label]))

    active = np.flatnonzero(counts)
    if not len(active):
        return {"map50": 0.0, "map75": 0.0, "map50_95": 0.0, "per_class": {}}
    ap = np.zeros((len(active), len(_IOUS)))
    per_class = {}
    for row, label in enumerate(active):
        recall50 = recall75 = 0.0
        if scores[label]:
            order = np.argsort(-np.concatenate(scores[label]), kind="stable")
            hits = np.concatenate(matches[label])[order]
            ap[row] = _average_precision(hits, counts[label])
            recall50 = float(hits[:, 0].sum() / counts[label])
            recall75 = float(hits[:, 5].sum() / counts[label])
        per_class[int(label)] = dict(gt=int(counts[label]), ap50=float(ap[row, 0]),
                                     ap75=float(ap[row, 5]), ap=float(ap[row].mean()),
                                     recall50=recall50, recall75=recall75)
    return {"map50": float(ap[:, 0].mean()), "map75": float(ap[:, 5].mean()),
            "map50_95": float(ap.mean()), "per_class": per_class}
