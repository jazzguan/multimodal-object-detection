"""Recheck the CP6 scene grouping against the actual COCO training inputs."""
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image

from cp17_detector import COCO, ROOT, read, save
from eval_cp18a import OUT


def audit():
    records = read(COCO / "train_triplets.json")
    names = sorted(records)
    families = {r["name"]: r["filename_group"] for r in read(ROOT / "split-groups.json")["images"]}
    if set(families) != set(names) or len(names) != 2000:
        raise ValueError("Incorrect Train2000 manifest")
    # Rebuild grouped_folds.py's components independently of fold assignment.
    parent = list(range(len(names)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(i, j):
        a, b = sorted((root(i), root(j)))
        parent[b] = a

    thumbs = np.empty((len(names), 24*14*3), dtype=np.int16)
    family_index = {}
    for i, name in enumerate(names):
        if families[name]:
            join(i, family_index.setdefault(families[name], i))
        with Image.open(records[name]["visible"]) as im:
            thumbs[i] = np.asarray(im.convert("RGB").resize((24, 14))).ravel()
        for j in np.flatnonzero(np.abs(thumbs[:i] - thumbs[i]).mean(axis=1) <= 4.):
            join(i, j)
    scenes = {n: names[root(i)] for i, n in enumerate(names)}
    counts, assignment = Counter(), {}
    for fold in range(5):
        parts = []
        for part, expected in (("train", 1600), ("val", 400)):
            images = read(COCO / f"fold{fold}/{part}_coco.json")["images"]
            keys = {im["file_name"] for im in images}
            if len(images) != expected or len(keys) != expected:
                raise ValueError(f"Invalid fold {fold} {part}")
            parts.append(keys)
        train, val = parts
        if train & val or train | val != set(names) or {scenes[n] for n in train} & {scenes[n] for n in val}:
            raise ValueError(f"Leakage fold {fold}")
        counts.update(val)
        assignment.update(dict.fromkeys(val, fold))
    if counts != Counter(names):
        raise ValueError("Incomplete OOF coverage")
    save(OUT / "groups.json", {"images": [dict(name=n, scene_group=scenes[n], fold=assignment[n]) for n in names]})
    print(f"Verified 5 x 400 unique validation images, {len(set(scenes.values()))} disjoint scene groups", flush=True)
