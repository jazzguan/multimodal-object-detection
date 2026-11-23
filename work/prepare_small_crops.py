"""Add aligned, small-object crops from the existing Train2000 train fold."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import cv2
import yaml


def boxes_for(image: Path):
    label = image.parent.parent / "labels_clean" / f"{image.stem}.txt"
    for line in label.read_text(encoding="utf-8").splitlines():
        cls, x, y, w, h = map(float, line.split())
        yield int(cls), x - w / 2, y - h / 2, x + w / 2, y + h / 2


def crop_labels(boxes, bounds):
    x0, y0, x1, y1 = bounds
    output = []
    for cls, left, top, right, bottom in boxes:
        a, b, c, d = max(left, x0), max(top, y0), min(right, x1), min(bottom, y1)
        if a >= c or b >= d:
            continue
        fraction = (c - a) * (d - b) / ((right - left) * (bottom - top))
        if fraction < 0.45:
            return None  # Avoid creating visible but unlabeled fragments.
        cx, cy = ((a + c) / 2 - x0) / (x1 - x0), ((b + d) / 2 - y0) / (y1 - y0)
        w, h = (c - a) / (x1 - x0), (d - b) / (y1 - y0)
        output.append(f"{cls} {cx:.8f} {cy:.8f} {w:.8f} {h:.8f}")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=420)
    args = parser.parse_args()

    config = yaml.safe_load(args.data.read_text(encoding="utf-8"))
    train = Path(config["train"]).read_text(encoding="utf-8").splitlines()
    validation = Path(config["val"]).read_text(encoding="utf-8").splitlines()
    train_paths = list(dict.fromkeys(Path(name) for name in train if name.strip()))
    val_stems = {Path(name).stem for name in validation if name.strip()}
    if any(path.stem in val_stems or path.parent.parent.name != "Train2000" for path in train_paths):
        raise ValueError("Expected disjoint Train2000 folds")

    annotations = {path: list(boxes_for(path)) for path in train_paths}
    class_counts = Counter(box[0] for boxes in annotations.values() for box in boxes)
    targets = []
    for path, boxes in annotations.items():
        for cls, x0, y0, x1, y1 in boxes:
            area = (x1 - x0) * (y1 - y0)
            if 0.0003 <= area <= 0.004:
                targets.append((class_counts[cls], area, path, cls, (x0 + x1) / 2, (y0 + y1) / 2))

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    for folder in ("visible", "infrared", "depth", "labels_clean"):
        (out / folder).mkdir()

    generated = {}
    selected_classes = Counter()
    for _, _, path, cls, center_x, center_y in sorted(targets):
        if len(generated) >= args.limit:
            break
        if path in generated:
            continue
        images = [cv2.imread(str(path.parent.parent / modality / path.name), cv2.IMREAD_UNCHANGED)
                  for modality in ("visible", "infrared", "depth")]
        if any(image is None for image in images):
            raise ValueError(f"Could not decode the three modalities for {path.name}")
        height, width = images[0].shape[:2]
        if any(image.shape[:2] != (height, width) for image in images):
            raise ValueError(f"Unaligned shape for {path.name}")

        crop_w, crop_h = round(width * 0.64), round(height * 0.64)
        left = max(0, min(width - crop_w, round(center_x * width - crop_w / 2)))
        top = max(0, min(height - crop_h, round(center_y * height - crop_h / 2)))
        right, bottom = left + crop_w, top + crop_h
        labels = crop_labels(annotations[path], (left / width, top / height, right / width, bottom / height))
        if not labels:
            continue

        stem = f"smallcrop_{path.stem}"
        for modality, image in zip(("visible", "infrared", "depth"), images):
            if not cv2.imwrite(str(out / modality / f"{stem}.png"), image[top:bottom, left:right]):
                raise OSError(f"Could not write {modality} for {stem}")
        (out / "labels_clean" / f"{stem}.txt").write_text("\n".join(labels) + "\n", encoding="utf-8")
        generated[path] = out / "visible" / f"{stem}.png"
        selected_classes[cls] += 1

    if not generated:
        raise ValueError("No usable crops produced")

    manifest = out / "train.txt"
    manifest.write_text("\n".join(train + [path.as_posix() for path in generated.values()]) + "\n", encoding="utf-8")
    config.pop("test", None)
    config["train"] = manifest.as_posix()
    (out / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    print(f"Original samples {len(train)}. Extra crops {len(generated)}. Target classes {dict(selected_classes)}.")
    print(out / "data.yaml")


if __name__ == "__main__":
    main()
