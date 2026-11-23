"""Add labeled Train2000 images while preserving an untouched holdout."""

from __future__ import annotations

import argparse
import random
import sys
from collections import Counter
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from competition import NAMES, ROOT, TRAIN_ROOT, WORK, checked_pairs


def read_split(path):
    return [Path(line).resolve(strict=True) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def classes_for(path):
    label = TRAIN_ROOT / "labels_clean" / f"{path.stem}.txt"
    return Counter(int(line.split()[0]) for line in label.read_text(encoding="utf-8").splitlines() if line.strip())


def choose_holdout(original_val, classes, size):
    total = sum(classes.values(), Counter())
    target_fraction = size / len(original_val)
    best = None
    for seed in range(512):
        subset = random.Random(seed).sample(original_val, size)
        counts = sum((classes[path] for path in subset), Counter())
        if any(counts[c] == 0 for c in range(len(NAMES))):
            continue
        distance = sum(abs(counts[c] / total[c] - target_fraction) for c in range(len(NAMES)))
        if best is None or distance < best[0]:
            best = (distance, seed, subset, counts)
    if best is None:
        raise ValueError("Could not retain every class on the new holdout")
    return best[1:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--holdout-size", type=int, default=100)
    args = parser.parse_args()
    original_train = read_split(WORK / "splits" / "train.txt")
    original_val = read_split(WORK / "splits" / "val.txt")
    train_set = set(original_train)
    val_set = set(original_val)
    official = {path.resolve(strict=True) for path in checked_pairs(TRAIN_ROOT)}
    if train_set & val_set or train_set | val_set != official or len(official) != 2000:
        raise ValueError("The original splits do not partition Train2000")
    if len(val_set) != len(original_val) or not 0 < args.holdout_size < len(original_val):
        raise ValueError("The original validation split or requested holdout size is invalid")

    classes = {path: classes_for(path) for path in original_val}
    seed, holdout, counts = choose_holdout(original_val, classes, args.holdout_size)
    holdout_set = set(holdout)
    additions = []
    for path in original_val:
        if path in holdout_set:
            continue
        present = classes[path]
        repetitions = 4 if 11 in present else 2 if 1 in present or 7 in present else 1
        additions.extend([path] * repetitions)
    train = original_train + additions
    if set(train) & holdout_set or set(train) | holdout_set != official:
        raise ValueError("The expanded splits do not partition Train2000")

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    for name, paths in (("train", train), ("val", holdout)):
        (output / f"{name}.txt").write_text("\n".join(path.as_posix() for path in paths) + "\n", encoding="utf-8")
    config = {
        "path": ROOT.as_posix(),
        "train": (output / "train.txt").as_posix(),
        "val": (output / "val.txt").as_posix(),
        "channels": 7,
        "names": dict(enumerate(NAMES)),
    }
    data = output / "data.yaml"
    data.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(f"{len(set(train))} unique training images, {len(train)} train entries, {len(holdout)} held out, seed {seed}")
    print("Holdout class boxes:", dict(sorted(counts.items())))
    print(data)


if __name__ == "__main__":
    main()
