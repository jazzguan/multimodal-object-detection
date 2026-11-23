"""Prepare a label-free Test1000 COCO manifest and Co-DETR inference config."""

import argparse
import json
from pathlib import Path
import sys

from mmcv import Config
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from competition import NAMES, TEST_ROOT, checked_pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    cfg = Config.fromfile(str(args.config))
    if tuple(cfg.data.test.classes) != tuple(NAMES):
        raise ValueError("Co-DETR class order differs from the competition class order")
    categories = [dict(id=index, name=name) for index, name in enumerate(NAMES)]
    paths = checked_pairs(TEST_ROOT)
    if len({path.stem for path in paths}) != 1000 or len(paths) != 1000:
        raise ValueError("Test1000 must have 1000 unique image stems")
    images = []
    for index, path in enumerate(paths, start=1):
        with Image.open(path) as image:
            images.append(dict(id=index, file_name=path.name, width=image.width, height=image.height))
    manifest = args.output / "test1000.json"
    manifest.write_text(json.dumps(dict(images=images, categories=categories, annotations=[])),
                        encoding="utf-8")
    cfg.data.test.ann_file = manifest.resolve().as_posix()
    cfg.data.test.img_prefix = (TEST_ROOT / "visible").resolve().as_posix()
    cfg.dump((args.output / "test_config.py").as_posix())
    print(f"Prepared {len(paths)} unlabelled test images")


if __name__ == "__main__":
    main()
