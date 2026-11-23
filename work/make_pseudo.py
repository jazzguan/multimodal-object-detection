"""Fuse cached seven-member test predictions into pseudo labels for Test1000.

Writes YOLO-format labels into data/Test1000/labels_clean and builds a combined
train list (Train2000 train split + Test1000 pseudo-labelled images).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work"))

import ensemble  # noqa: E402
from auto_pipeline import BASE_MEMBERS, scaled  # noqa: E402

CONF = 0.30
IOU = 0.70
OUT = ROOT / "data" / "Test1000" / "labels_clean"
LIST = ROOT / "work" / "splits" / "pseudo_train.txt"


def xyxy_to_cxcywh(x1, y1, x2, y2):
    return (x1 + x2) / 2, (y1 + y2) / 2, max(0.0, x2 - x1), max(0.0, y2 - y1)


def main() -> None:
    models = []
    for tag, path, imgsz, weight, fr in BASE_MEMBERS:
        preds = ensemble.predictions(path, "test", imgsz, "0", faster_rcnn=fr)
        models.append(scaled(preds, weight))
        print("member ready", tag, flush=True)

    fused = ensemble.fuse(models, IOU)
    OUT.mkdir(parents=True, exist_ok=True)

    n_img = 0
    n_box = 0
    per_class = [0] * 12
    for stem, rows in fused.items():
        kept = [r for r in rows if r[5] >= CONF][:100]
        lines = []
        for r in kept:
            c = int(r[0])
            cx, cy, w, h = xyxy_to_cxcywh(*r[1:5])
            lines.append(f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
            per_class[c] += 1
            n_box += 1
        (OUT / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        if kept:
            n_img += 1

    train_lines = [x for x in (ROOT / "work" / "splits" / "train.txt").read_text(encoding="utf-8").splitlines() if x]
    test_paths = [str(p) for p in ensemble.files("test")]
    LIST.write_text("\n".join(train_lines + test_paths) + "\n", encoding="utf-8")

    print(f"images_with_labels={n_img} boxes={n_box} avg={n_box / max(1, n_box):.2f}")
    print("per_class", per_class)
    print("train_list", len(train_lines), "+", len(test_paths), "=", len(train_lines) + len(test_paths))


if __name__ == "__main__":
    main()
