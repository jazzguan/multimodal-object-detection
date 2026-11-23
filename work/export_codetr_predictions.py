from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mmcv
from mmcv import Config

REPO = Path(r"D:\NN\work\external\Co-DETR")
sys.path.insert(0, str(REPO))
from mmdet.datasets import build_dataset  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("predictions", type=Path, help="Pickle written by Co-DETR tools/test.py")
    parser.add_argument("output", type=Path, help="Normalized competition prediction JSON; must not exist")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)

    cfg = Config.fromfile(str(args.config))
    dataset = build_dataset(cfg.data.test)
    results = mmcv.load(str(args.predictions))
    if len(results) != len(dataset.data_infos):
        raise ValueError(f"Result count {len(results)} != dataset count {len(dataset.data_infos)}")

    output = {}
    total_boxes = 0
    for info, class_results in zip(dataset.data_infos, results):
        name = Path(info["file_name"]).stem
        if name in output:
            raise ValueError(f"Duplicate image stem: {name}")
        width = float(info["width"])
        height = float(info["height"])
        if len(class_results) != len(dataset.CLASSES):
            raise ValueError(f"{name}: {len(class_results)} classes != {len(dataset.CLASSES)}")
        rows = []
        for class_id, detections in enumerate(class_results):
            for detection in detections:
                x0, y0, x1, y1, score = [float(value) for value in detection]
                row = [
                    class_id,
                    min(1.0, max(0.0, x0 / width)),
                    min(1.0, max(0.0, y0 / height)),
                    min(1.0, max(0.0, x1 / width)),
                    min(1.0, max(0.0, y1 / height)),
                    score,
                ]
                if row[3] > row[1] and row[4] > row[2]:
                    rows.append(row)
        output[name] = sorted(rows, key=lambda row: -row[5])
        total_boxes += len(rows)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, separators=(",", ":")), encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "images": len(output),
        "boxes": total_boxes,
        "classes": list(dataset.CLASSES),
        "min_boxes": min(map(len, output.values())),
        "max_boxes": max(map(len, output.values())),
    }, indent=2))


if __name__ == "__main__":
    main()
