"""Sliced (SAHI-style) inference for the 7-channel detector, evaluated on val."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "baseline"))

import ensemble  # noqa: E402
from competition import TEST_ROOT, WORK  # noqa: E402
from ultralytics import YOLO  # noqa: E402
from ultralytics.data.multimodal import read_three_modal_image  # noqa: E402


def tiles_2d(size: tuple[int, int], n: int, overlap: float):
    h, w = size
    span_h = int(round(h * (1 + overlap) / n))
    span_w = int(round(w * (1 + overlap) / n))
    step_h = max(1, (h - span_h) // max(1, n - 1)) if n > 1 else 1
    step_w = max(1, (w - span_w) // max(1, n - 1)) if n > 1 else 1
    out = []
    for i in range(n):
        y0 = min(max(0, i * step_h), h - span_h)
        for j in range(n):
            x0 = min(max(0, j * step_w), w - span_w)
            out.append((y0, min(h, y0 + span_h), x0, min(w, x0 + span_w)))
    return out


def nms_rows(rows: list[list[float]], iou_thr: float) -> list[list[float]]:
    if not rows:
        return []
    arr = np.array(rows, dtype=float)
    order = np.argsort(-arr[:, 5])
    keep: list[int] = []
    boxes = arr[:, 1:5]
    while order.size:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        a = boxes[i]
        b = boxes[rest]
        xy1 = np.maximum(a[:2], b[:, :2])
        xy2 = np.minimum(a[2:], b[:, 2:])
        wh = np.maximum(xy2 - xy1, 0)
        inter = wh[:, 0] * wh[:, 1]
        area_a = max((a[2] - a[0]) * (a[3] - a[1]), 1e-9)
        area_b = np.maximum((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]), 1e-9)
        ov = inter / (area_a + area_b - inter + 1e-12)
        order = rest[ov <= iou_thr]
    return [rows[k] for k in keep]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("weights", type=Path)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--n", type=int, default=2, help="tiles per side")
    ap.add_argument("--overlap", type=float, default=0.2)
    ap.add_argument("--merge-iou", type=float, default=0.55)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--device", default="0")
    ap.add_argument("--with-full", action="store_true", help="also run one full-image view")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    model = YOLO(str(args.weights))
    paths = ensemble.files("val")
    if args.limit:
        paths = paths[: args.limit]
    truth = ensemble.labels()
    pred: dict[str, list[list[float]]] = {}

    for idx, p in enumerate(paths, 1):
        arr = read_three_modal_image(p)
        h, w = arr.shape[:2]
        tiles = tiles_2d((h, w), args.n, args.overlap)
        per_class: dict[int, list[list[float]]] = {}
        views = [(0, h, 0, w)] if args.with_full else []
        views.extend(tiles)
        for y0, y1, x0, x1 in views:
            crop = np.ascontiguousarray(arr[y0:y1, x0:x1])
            res = model.predict(source=[crop], imgsz=args.imgsz, conf=args.conf, iou=0.65,
                                max_det=100, verbose=False, device=args.device)
            r = res[0]
            if r.boxes is None or len(r.boxes) == 0:
                continue
            xyxy = r.boxes.xyxy.cpu().numpy()
            cls = r.boxes.cls.cpu().numpy().astype(int)
            conf = r.boxes.conf.cpu().numpy()
            ch, cw = crop.shape[:2]
            xyxy[:, [0, 2]] = (xyxy[:, [0, 2]] + x0) / w
            xyxy[:, [1, 3]] = (xyxy[:, [1, 3]] + y0) / h
            np.clip(xyxy, 0, 1, out=xyxy)
            for c, box, s in zip(cls, xyxy, conf):
                per_class.setdefault(int(c), []).append([int(c), *[float(v) for v in box], float(s)])
        rows: list[list[float]] = []
        for c, boxes in per_class.items():
            rows.extend(nms_rows(boxes, args.merge_iou))
        pred[p.stem] = rows
        if idx % 50 == 0:
            print("done", idx, flush=True)

    ap_val, cls_ap = ensemble.average_precision(pred, {k: v for k, v in truth.items() if k in pred})
    print(f"sliced {args.weights.name} n={args.n} overlap={args.overlap} imgsz={args.imgsz} full={args.with_full} -> {ap_val:.5f}", flush=True)
    print(list(zip(ensemble.NAMES, np.round(cls_ap, 3))), flush=True)


if __name__ == "__main__":
    main()
