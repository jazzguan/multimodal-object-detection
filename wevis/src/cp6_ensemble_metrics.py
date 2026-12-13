"""Measure adding a second held-out VLM on the common 400 calibration images."""
from pathlib import Path

from compare_vlm import heldout, write_json
from data import _read_labels
from ensemble_wevis import apply, fuse
from metrics import evaluate_map
from run_cp6 import blend, load, tta


def main():
    root = Path("runs/cp6")
    reference = Path("runs/cp5")
    split = Path("runs/cp6-folds")
    names, data = heldout()
    calibration = load(reference / "calibration.json")
    detector = load(reference / "detector-val.json")
    original_train = {r["name"] for r in load("runs/sft-data/train.json")}
    if original_train.intersection(names):
        raise ValueError("Historical model saw an evaluation image")
    fold_for = {}
    for index in range(5):
        meta = split / f"fold{index}"
        unseen = {r["name"] for r in load(meta / "val.json")}
        train = {r["name"] for r in load(meta / "train.json")}
        if unseen & train or unseen & fold_for.keys():
            raise ValueError("Overlapping fold partitions")
        fold_for.update(dict.fromkeys(unseen, index))

    historical, folded, paired = [], [], []
    for name in names:
        rows = detector[Path(name).stem]
        original, mirror = (load(reference / view / "val/samples" / (name + ".json"))
                            for view in ("original", "mirror"))
        _, historical_vlm, historical_mix = apply(original, mirror, rows, calibration)
        fold_vlm, _, _ = tta(root / f"fold{fold_for[name]}", name, calibration, "val")
        historical.append(historical_mix)
        folded.append(blend(fold_vlm, rows, calibration))
        paired.append(blend(fuse([historical_vlm, fold_vlm], [[1.] * 12] * 2), rows, calibration))

    truth = [_read_labels(data[name][3]) for name in names]
    result = {key: evaluate_map(rows, truth) for key, rows in
              (("historical", historical), ("fold", folded), ("pair", paired))}
    for key, path in (("historical", reference), ("fold", root)):
        if abs(result[key]["map50_95"] - load(path / "val-400.json")["metrics"]["map50_95"]) > 1e-10:
            raise ValueError(f"Could not reproduce the {key} control")
    write_json(root / "ensemble-comparison.json", dict(count=len(names), **result))


if __name__ == "__main__":
    main()
