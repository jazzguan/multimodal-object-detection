"""Test confidence and class-wise NMS settings on the held-out training split."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ensemble import average_precision, iou, labels, predictions


def filter_boxes(data: dict, conf: float, nms_iou: float) -> dict:
    result = {}
    for name, rows in data.items():
        kept = []
        for row in sorted(rows, key=lambda x: x[5], reverse=True):
            if row[5] < conf:
                continue
            same_class = [x for x in kept if int(x[0]) == int(row[0])]
            if same_class and np.max(iou(np.asarray(row[1:5]), np.asarray([x[1:5] for x in same_class]))) >= nms_iou:
                continue
            kept.append(row)
        result[name] = kept[:100]
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("weights", type=Path)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    data = predictions(args.weights, "val", args.imgsz, args.device)
    truth = labels()
    for conf in (0.001, 0.003, 0.01, 0.02, 0.05):
        for nms_iou in (0.45, 0.55, 0.65):
            value, _ = average_precision(filter_boxes(data, conf, nms_iou), truth)
            print(f"conf={conf:.3f} nms_iou={nms_iou:.2f} map={value:.6f}", flush=True)


if __name__ == "__main__":
    main()
