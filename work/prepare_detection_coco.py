"""Export the fixed Train2000 splits as RGB COCO annotation files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from competition import NAMES, TRAIN_ROOT, WORK


def exported_paths(list_path, rgb_root):
    files = [Path(line).resolve(strict=True) for line in list_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not files or any(not path.is_relative_to(rgb_root) for path in files):
        raise ValueError(f"Split must refer exclusively to official labeled RGB images: {list_path}")
    return files


def convert(paths, rgb_root):
    categories = [{"id": index, "name": name, "supercategory": "object"} for index, name in enumerate(NAMES)]
    result = {"info": {"description": "Train2000 fixed split"}, "licenses": [], "images": [],
              "annotations": [], "categories": categories}
    for image_id, path in enumerate(paths, start=1):
        with Image.open(path) as image:
            width, height = image.size
        result["images"].append({"id": image_id, "file_name": path.relative_to(rgb_root).as_posix(),
                                 "width": width, "height": height})
        label_file = TRAIN_ROOT / "labels_clean" / f"{path.stem}.txt"
        for line in label_file.read_text(encoding="utf-8").splitlines():
            cls, cx, cy, w, h = line.split()
            cls = int(cls)
            cx, cy, w, h = map(float, (cx, cy, w, h))
            if not 0 <= cls < len(NAMES) or w <= 0 or h <= 0:
                raise ValueError(f"Invalid class or dimensions in {label_file}")
            left, top = max(0, (cx - w / 2) * width), max(0, (cy - h / 2) * height)
            right, bottom = min(width, (cx + w / 2) * width), min(height, (cy + h / 2) * height)
            box_width, box_height = right - left, bottom - top
            if box_width <= 0 or box_height <= 0:
                raise ValueError(f"Empty clipped box in {label_file}")
            result["annotations"].append({"id": len(result["annotations"]) + 1, "image_id": image_id,
                                          "category_id": cls, "bbox": [left, top, box_width, box_height],
                                          "area": box_width * box_height, "iscrowd": 0})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", type=Path, default=WORK / "splits")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rgb_root = (TRAIN_ROOT / "visible").resolve(strict=True)
    train = exported_paths(args.splits / "train.txt", rgb_root)
    val = exported_paths(args.splits / "val.txt", rgb_root)
    if set(train) & set(val) or len(set(val)) != len(val):
        raise ValueError("Training and validation RGB images must be disjoint")
    args.output.mkdir(parents=True, exist_ok=False)
    for name, paths in (("train", train), ("val", val)):
        coco = convert(paths, rgb_root)
        (args.output / f"{name}.json").write_text(json.dumps(coco, separators=(",", ":")), encoding="utf-8")
        print(f"{name}: {len(paths)} entries ({len(set(paths))} distinct images), {len(coco['annotations'])} boxes")
    print(f"RGB image root: {rgb_root}")


if __name__ == "__main__":
    main()
