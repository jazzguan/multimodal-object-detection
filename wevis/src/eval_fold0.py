"""Verify the Fold 0 handoff and compare a detector with the locked two-way baseline."""
import argparse
from pathlib import Path, PureWindowsPath

import numpy as np

from cp20_area_rerank import rerank_area
from cp20_cp21a_validate import cross, DET
from cp20_phase45_calibration import xclass_suppress
from fuse_teammate import read_gt
from import_module import check_rows, digest, read_json, unique_pairs
from pool_metrics import bootstrap, map_on
from replay_release import ROOT, python_fuse
from run_cp20_cross import aligned

FOLDER = ROOT / "fold0"


def stem(name):
    # Also accept the absolute D:/NN paths in the original detector lists on Linux.
    return PureWindowsPath(name).stem


def check_training(path, groups, holdout):
    names = {stem(s.strip()) for s in path.read_text(encoding="utf-8-sig").splitlines() if s.strip()}
    if not names or names - groups.keys():
        raise ValueError(f"Empty list or unknown training IDs: {sorted(names - groups.keys())[:5]}")
    shared = {groups[n] for n in names} & {groups[n] for n in holdout}
    if shared:
        raise ValueError(f"{path.name}: training overlaps Fold 0: {len(names & holdout)} images, "
                         f"{len(shared)} shared scene groups")
    print(f"{path.name}: {len(names)} training IDs verified, no Fold 0 scenes shared")


def load_rows(path, names, fmt="xywh"):
    rows = unique_pairs((stem(k), v) for k, v in read_json(path).items())
    if rows.keys() != set(names):
        raise ValueError(f"{path.name}: expected {len(names)} images, "
                         f"{len(set(names) - rows.keys())} missing, {len(rows.keys() - set(names))} extra")
    for n, boxes in rows.items():
        if fmt == "xyxy":
            boxes = [[c, (l+r)/2, (t+b)/2, r-l, b-t, s] for c, l, t, r, b, s in boxes]
        rows[n] = check_rows(boxes, n)
    return rows


def merge(leg, cp, ids, detector=None):
    pred, _ = cross(leg, detector, cp, ids, DET["s"], fuse_fn=python_fuse)
    return rerank_area(pred, .05)


def equivalent(left, right):
    # Different NumPy builds or math libraries may round the last bit differently.
    return left.keys() == right.keys() and all(
        len(left[n]) == len(right[n]) and np.allclose(left[n], right[n], rtol=0, atol=1e-12)
        for n in left
    )


def verify(train_list=None):
    info = read_json(FOLDER / "manifest.json")
    for filename, expected in info["sha256"].items():
        if digest(FOLDER / filename) != expected:
            raise ValueError(f"Checksum mismatch: {filename}")
    images = read_json(FOLDER / "images.json")
    ids = sorted(images)
    records = read_json(ROOT / "splits/groups.json")["images"]
    groups = unique_pairs((stem(r["name"]), r["scene_group"]) for r in records)
    scenes = {n: images[n]["scene_group"] for n in ids}
    if len(ids) != 400 or len(set(scenes.values())) != 310 or any(groups[n] != scenes[n] for n in ids):
        raise ValueError("Unexpected Fold 0 scenes")
    for file, is_val in (("val400.txt", True), ("train1600.txt", False)):
        expected = {r["name"] for r in records if (r["fold"] == 0) == is_val}
        actual = (FOLDER / file).read_text(encoding="utf-8").splitlines()
        if len(actual) != len(expected) or set(actual) != expected:
            raise ValueError(f"Unexpected split: {file}")
        if is_val and [images[n]["name"] for n in ids] != actual:
            raise ValueError("Name and image metadata mismatch")
    check_training(FOLDER / "train1600.txt", groups, set(ids))
    if train_list is not None:
        check_training(train_list, groups, set(ids))

    raw = load_rows(FOLDER / "vlm_cp21b_raw_val400.json", ids)
    leg = load_rows(FOLDER / "vlm_cp21b_cp9_val400.json", ids)
    knots = read_json(ROOT / "release/recipe.json")["cp21b"]["calibration"]
    if not equivalent(aligned(raw, ids, knots["source"], knots["target"]), leg):
        raise ValueError("CP9 calibration mismatch")
    cp = load_rows(FOLDER / "cp18a_val400_xc.json", ids)
    before = load_rows(FOLDER / "cp18a_fold0_top150.json", ids)
    if xclass_suppress(before, ids)[0] != cp:
        raise ValueError("CP18a cross-class suppression mismatch")
    runs = {
        "cp21b_merged": load_rows(FOLDER / "cp21b_merged_val400.json", ids),
        "vlm_area": load_rows(FOLDER / "vlm_cp21b_area_val400.json", ids),
        "two_way": load_rows(FOLDER / "two_way_val400.json", ids),
    }
    if not equivalent(rerank_area(raw, .2), runs["vlm_area"]) or not equivalent(
        merge(leg, cp, ids), runs["two_way"]
    ):
        raise ValueError("Fold 0 baseline mismatch")
    subsets = info["subsets"]
    tm = load_rows(FOLDER / "tm_val77_cut013.json", subsets["77"])
    history = merge(leg, cp, sorted(tm), tm)
    for count, names in subsets.items():
        if len(set(names)) != int(count) or not set(names) <= tm.keys():
            raise ValueError(f"Invalid historical subset {count}")
        runs["historical_" + count] = {n: history[n] for n in names}
    print("Verified 400 images, 310 scenes, CP9 calibration and two-way fusion")
    return info, scenes, runs, leg, cp


def evaluate(labels, bundle, candidate=None, fmt=None, repetitions=0):
    info, scenes, runs, leg, cp = bundle
    ids = sorted(scenes)
    gt = {n: read_gt(labels / (n + ".txt")).astype(np.float32).astype(float) for n in ids}
    for tag, rows in runs.items():
        result = map_on(rows, gt, sorted(rows))
        if any(abs(result[k]-v) > 1e-9 for k, v in info["metrics"][tag].items()):
            raise ValueError(f"{tag}: different metrics, check original labels and class order")
        print(f"{tag:18s}  n={len(rows):3d}  mAP50-95={result['map50_95']:.8f}")
    if candidate is None:
        return
    det = load_rows(candidate, ids, fmt)
    p = merge(leg, cp, ids, det)
    base = runs["two_way"]
    value = map_on(p, gt, ids)["map50_95"]
    gain = value - map_on(base, gt, ids)["map50_95"]
    print(f"with candidate      n=400  mAP50-95={value:.8f}  delta={gain*100:+.4f} pp vs two_way")
    if repetitions:
        # Both calls resample the same ordered scenes with the same seed.
        def draws(rows):
            return np.asarray(bootstrap(rows, gt, scenes, repetitions, return_draws=True))
        lo, hi = np.percentile((draws(p) - draws(base)) * 100, [2.5, 97.5])
        print(f"Paired scene bootstrap 95% CI [{lo:+.4f}, {hi:+.4f}] pp")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-list", type=Path, help="One training image name or path per line")
    parser.add_argument("--labels", type=Path, help="Original Train2000/labels directory for scoring")
    parser.add_argument("--candidate", type=Path, help="New detector JSON on the same 400 images")
    parser.add_argument("--format", choices=("xywh", "xyxy"), help="Normalized candidate coordinates")
    parser.add_argument("--bootstrap", type=int, default=0, help="Optional paired scene resamples")
    args = parser.parse_args()
    if args.candidate and not args.format:
        parser.error("Specify --format xyxy or --format xywh for the candidate")
    if args.bootstrap < 0 or (args.bootstrap and not args.candidate):
        parser.error("--bootstrap needs a candidate and a nonnegative count")
    if args.candidate and not args.train_list:
        print("Warning: candidate training overlap unchecked. Supply --train-list to audit it.")
    bundle = verify(args.train_list)
    if args.labels or args.candidate:
        labels = args.labels or ROOT.parent / "data/Train2000/labels"
        evaluate(labels, bundle, args.candidate, args.format, args.bootstrap)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from error
