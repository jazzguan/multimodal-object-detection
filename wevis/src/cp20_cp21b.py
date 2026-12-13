"""Fold 0 only. Run python cp20_cp21b.py, then python cp20_cp21b_report.py."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

from PIL import Image
import numpy as np

from cp20_cp21a import Pool, checked, CP14, BASE, quick_map, read_json, save, rerank_area
from run_cp20_cross import DATA, read_gt

OUT = Path("runs/cp21b-prestudy")
INPUT = Path("runs/cp21b")
VIEWS = ("highres", "mirror", "reverse")
DROP = ("legacy_gray", "gray_cp11_tiles", "wevis4_cp11_tiles")
GRID = sorted(product((.5, .75, 1., 1.25, 1.5), repeat=2), key=lambda p: abs(p[0]-p[1]))
ALPHAS = (.2, .15, .25)


def context():
    folds = {Path(n).stem: f for n, f in read_json(CP14/"val-400.json")["fold_by_name"].items()}
    official = [r for r in read_json("../splits/groups.json")["images"] if r["fold"] == 0]
    scenes = {Path(r["name"]).stem: r["scene_group"] for r in official}
    assert folds.keys() == scenes.keys() and len(folds) == 400 and len(set(scenes.values())) == 310
    assert len(set(zip(scenes.values(), (folds[n] for n in scenes)))) == 310
    sizes = {}
    for r in official:
        with Image.open(DATA/"Train2000/visible"/r["name"]) as im:
            sizes[Path(r["name"]).stem] = im.size
    gt = {n: read_gt(DATA/"Train2000/labels"/(n+".txt")).astype(np.float32).astype(float) for n in folds}
    blind = read_json(BASE/"ablation-doubleblind.json")["stems"]
    excluded = {scenes[n] for n in blind["all_double_blind"]}
    clean = sorted(n for n in folds if scenes[n] not in excluded)
    return folds, scenes, sizes, gt, clean


def inputs(split, ids):
    data = checked(split, ids)
    for view in ((*VIEWS, "merged") if split == "val400" else VIEWS):
        p = read_json(INPUT/split/(view+".json"))
        if p.keys() != set(ids) or any(min(r[3:5]) <= 0 for rows in p.values() for r in rows):
            raise ValueError(view)
        rerank_area(p, 0)
        data["b_"+view] = p
    return data


def predict(pool, ids, fold, point, prune=False, views=VIEWS):
    return pool.predict(ids, fold, (1., 1.), additions={"b_"+v: point for v in views},
                        drop=DROP if prune else ())


def scan(job):
    f, prune = job
    folds, _, sizes, gt, clean = context()
    ids = sorted(folds)
    pool = Pool(sizes, inputs("val400", ids))
    fit = [n for n in ids if folds[n] != f]
    group = [n for n in ids if folds[n] == f]
    scores, inner, held, blind = [], [], [], []
    for point in GRID:
        p = predict(pool, ids, f, point, prune)[0]
        held.append({n: p[n] for n in group})
        # The four inner validation blocks share a frozen outer pool. Store
        # block scores and select by pooled AP so rare classes retain support.
        ranked = [rerank_area({n: p[n] for n in fit}, a) for a in ALPHAS]
        blind.append(float(quick_map({n: ranked[0][n] for n in clean if folds[n] != f}, gt)))
        scores.append([float(quick_map(q, gt)) for q in ranked])
        inner.append([[float(quick_map({n: q[n] for n in fit if folds[n] == g}, gt))
                       for g in range(5) if g != f] for q in ranked])
    print(f, prune, max(map(max, scores)), flush=True)
    return scores, held, inner, blind


def select(scores, tune=False):
    return max(product(range(len(scores)), range(len(ALPHAS) if tune else 1)),
               key=lambda ij: scores[ij[0]][ij[1]])


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    _, _, _, gt, clean = context()
    with ProcessPoolExecutor(10) as workers:
        jobs = list(product((False, True), range(5)))
        data = dict(zip(jobs, workers.map(scan, [(f, d) for d, f in jobs])))
    result = {}
    for prune in (False, True):
        outer = [data[prune, f][0] for f in range(5)]
        grid = []
        for i, point in enumerate(GRID):
            p = {n: rows for f in range(5) for n, rows in data[prune, f][1][i].items()}
            q = rerank_area(p, .2)
            grid.append(dict(point=point, full=float(quick_map(q, gt)),
                             clean=float(quick_map({n: q[n] for n in clean}, gt))))
        result[str(prune)] = dict(outer=outer, inner=[data[prune, f][2] for f in range(5)],
                                  blind=[data[prune, f][3] for f in range(5)],
                                  grid=grid, fixed=[select(s) for s in outer],
                                  tuned=[select(s, True) for s in outer])
    save(OUT/"selection.json", result)


if __name__ == "__main__":
    main()
