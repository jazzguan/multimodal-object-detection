"""Shared FP32 view pass for the two CP18a export policies."""
from pathlib import Path
import numpy as np
import torch

from cp17_detector import ROOT, Samples, fuse, image_views, tile_crops, write_cache, save
from infer_cp17a import load_detector
from train_cp17a import metrics

OUT = ROOT / "runs/cp18a"
POLICIES = ("wbf65", "sahi_fixed")


def xclass(rows, limit=150):
    if not rows:
        return []
    a = np.asarray(rows, dtype=np.float64)
    scores = a[:, 5]
    left = a[:, 1:3] - a[:, 3:5] / 2
    right = left + a[:, 3:5]
    area = a[:, 3:5].prod(1)
    suppress = np.zeros(len(a), dtype=bool)
    for i in np.flatnonzero(scores >= .15):
        ids = np.flatnonzero((a[:, 0] != a[i, 0]) & (scores < .75 * scores[i]) & ~suppress)
        overlap = np.maximum(0, np.minimum(right[ids], right[i]) - np.maximum(left[ids], left[i])).prod(1)
        suppress[ids[overlap >= .95 * (area[ids] + area[i] - overlap)]] = True
    scores[suppress] *= .3
    return [[int(a[i, 0]), *a[i, 1:].tolist()] for i in np.argsort(-scores, kind="stable")[:limit]]


def export(fold):
    ckpt = (OUT / f"fold{fold}-tri" if fold else ROOT / "runs/cp17a-fold0-tri") / "best.pt"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, state = load_detector(ckpt, "a", "cuda")
    if state["fold"] != fold or state["rgb_only"] or "ema" not in state or (fold == 0 and state["epoch"] != 20):
        raise ValueError(f"Incorrect checkpoint {ckpt}")
    print(f"Fold {fold} FP32 EMA epoch {state['epoch']}", flush=True)
    del state
    for split in ("val", "test"):
        caches = {p: {} for p in POLICIES}
        samples = Samples(split, fold)
        for idx, (name, paths, _) in enumerate(samples, 1):
            views, tiles = image_views(model, paths, [1152, 1280, 1344], True, "cuda", True, False, fixed_seams=True)
            views = [tuple(v.cpu() for v in view) for view in views]
            stem = Path(name).stem
            whole = xclass(fuse(views[:6], limit=None))
            caches["wbf65"][stem] = whole
            if tiles:
                w, h = paths["width"], paths["height"]
                regions = np.array(tile_crops(w, h)) / [w, h, w, h]
                combined = xclass(fuse(views, tile_count=tiles, tile_regions=regions, limit=None))
            else:
                combined = whole
            caches["sahi_fixed"][stem] = combined
            if idx % 25 == 0:
                print(f"fold={fold} {split} {idx}/{len(samples)}", flush=True)
        for policy, cache in caches.items():
            filename = f"fold{fold}_{split}{len(samples)}"
            write_cache(OUT / policy / (filename + "_top150.json"), cache, samples, limit=150)
            if split == "val":
                top = {n: rows[:100] for n, rows in cache.items()}
                score = metrics(top, samples)
                save(OUT / policy / (filename + ".metrics.json"), score)
                print(policy, score["map50_95"], flush=True)
