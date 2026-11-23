"""Generate pseudo labels for the unlabeled test split and build a mixed data yaml.

Usage (cloud, after a strong checkpoint exists):
    work/torch-env/bin/python pseudo_label.py --weights work/runs/cloud-yolo26m-1152-v1/weights/best.pt \
        --imgsz 1152 --conf 0.35 --device 0

It reuses the same inference path (and cache) as ensemble.py: conf 0.001, max_det 100,
NMS 0.65, then filters by --conf and writes YOLO-format labels for the test images.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ensemble
from competition import WORK


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--imgsz", type=int, default=1152)
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", type=Path, default=WORK / "pseudo")
    args = ap.parse_args()

    paths = ensemble.files("test")
    preds = ensemble.predictions(args.weights, "test", args.imgsz, args.device)

    label_dir = args.out / "labels"
    label_dir.mkdir(parents=True, exist_ok=True)
    kept_images: list[Path] = []
    total_boxes = 0
    per_class = [0] * 12

    for image in paths:
        rows = [r for r in preds.get(image.stem, []) if r[5] >= args.conf]
        if not rows:
            continue
        lines = []
        for cls, x1, y1, x2, y2, _conf in rows:
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            w, h = x2 - x1, y2 - y1
            if w <= 0 or h <= 0:
                continue
            lines.append(f"{int(cls)} {cx:.8f} {cy:.8f} {w:.8f} {h:.8f}\n")
            per_class[int(cls)] += 1
        if not lines:
            continue
        (label_dir / f"{image.stem}.txt").write_text("".join(lines), encoding="utf-8")
        kept_images.append(image)
        total_boxes += len(lines)

    if not kept_images:
        raise SystemExit("no pseudo labels produced; raise --conf? no, lower it")

    train_list = args.out / "train.txt"
    train_list.write_text("".join(f"{p.as_posix()}\n" for p in kept_images), encoding="utf-8")
    yaml_path = args.out / "data-pseudo.yaml"
    yaml_path.write_text(
        "path: {root}\n"
        "train:\n"
        "  - {base}\n"
        "  - {pseudo}\n"
        "val: {val}\n"
        "channels: 7\n"
        "names:\n".format(root=WORK.parent.as_posix(), base=(WORK / "splits" / "train.txt").as_posix(),
                          pseudo=train_list.as_posix(), val=(WORK / "splits" / "val.txt").as_posix())
        + "".join(f"  {i}: {n}\n" for i, n in [(0, "person"), (1, "boat"), (2, "animal"), (3, "seat"), (4, "sign"),
                                                (5, "bicycle"), (6, "car"), (7, "ball"), (8, "light"),
                                                (9, "garbage can"), (10, "uav"), (11, "tricycle")]),
        encoding="utf-8",
    )
    print(f"pseudo images: {len(kept_images)}  boxes: {total_boxes}  conf>={args.conf}")
    print("per class:", per_class)
    print("yaml:", yaml_path)


if __name__ == "__main__":
    main()
