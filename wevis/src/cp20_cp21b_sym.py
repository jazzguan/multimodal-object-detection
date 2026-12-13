"""CPU-only symmetric CP21b ablation. No Test1000 input."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from cp20_cp21b import (BASE, VIEWS, Pool, context, inputs, predict, read_json,
                        rerank_area, save)
from cp20_cp21b_report import (OLD, REG, DET, aligned, cp_input, cross, dashboard,
                               interval, measure)

OUT = Path("runs/cp21b-sym")
GRID = {f"{mode}-{w:.2f}": (w, mode == "align")
        for mode in ("raw", "align") for w in (.50, .67, .75, 1.)}
FIELDS = "map50_95 noTri map75 small_ap75 sign_ap75 light_ap 360p".split()


def scale(data, names):
    def median(keys):
        return np.median([r[5] for k in keys for n in names for r in data[k][n]])
    return float(median(["highres", "mirror"]) / median(["b_"+v for v in VIEWS]))


def rescale(data, factor):
    return {"b_"+v: {n: [r[:5]+[r[5]*factor] for r in rows]
                     for n, rows in data["b_"+v].items()} for v in VIEWS}


def fold_run(f):
    folds, _, sizes, gt, clean = context()
    ids = sorted(folds)
    fit = [n for n in ids if folds[n] != f]
    hold = [n for n in ids if folds[n] == f]
    data = inputs("val400", ids)
    pool = Pool(sizes, data)
    factor = scale(data, fit)
    assert 0 < factor <= 1
    out = {"44": pool.predict(hold, f, (1., 1.))[0],
           "46": predict(pool, hold, f, (1.5, .5))[0]}
    scores = {}
    for key, (w, adjust) in GRID.items():
        if adjust:
            pool.rows.update(rescale(data, factor))
        p = predict(pool, ids, f, (w, w))[0]
        out[key] = {n: p[n] for n in hold}
        q = rerank_area({n: p[n] for n in fit}, .2)
        scores[key] = dashboard({n: q[n] for n in clean if n in q}, gt, sizes)["map50_95"]
    choice = max(scores, key=scores.get)
    out["nested"] = out[choice]
    print(f, factor, choice, flush=True)
    return out, dict(factor=factor, scores=scores, choice=choice)


def evaluate(raw):
    folds, scenes, sizes, gt, clean = context()
    ids = sorted(folds)
    sets = read_json(BASE/"ablation-doubleblind.json")["stems"]
    pure = rerank_area(raw, .2)
    m, draws = measure(pure, gt, sizes, scenes)
    metrics = {"pure": m, "clean": dashboard({n: pure[n] for n in clean}, gt, sizes)}
    cp, tm = cp_input(ids), read_json(REG/"teammate/fold0_val.json")
    cal = read_json(OLD/"calibration.json")["knots"]["s"]
    leg = aligned(raw, ids, cal["source"], cal["target"])
    for tag, group in [("400", ids), ("77", sorted(sets["all_double_blind"])),
                       ("29", sorted(sets["unleaked_double_blind"]))]:
        assert len(group) == int(tag)
        p = cross(leg, None if tag == "400" else tm, cp, group, DET["s"])[0]
        metrics[tag] = dashboard(rerank_area(p, .05), gt, sizes)
    return {k: {field: v[field] for field in FIELDS} for k, v in metrics.items()}, draws["map50_95"]


def main():
    OUT.mkdir(exist_ok=True)
    folds, _, _, _, clean = context()
    assert len(clean) == 277
    with ProcessPoolExecutor(6) as workers:
        runs = list(workers.map(fold_run, range(5)))
        raw = {key: {n: rows for out, _ in runs for n, rows in out[key].items()}
               for key in runs[0][0]}
        assert raw["44"] == read_json(OLD/"raw.json")
        results = dict(zip(raw, workers.map(evaluate, raw.values())))
    table = {}
    for key, (m, draws) in results.items():
        ci = {k: interval(draws-results[k][1]) for k in ("44", "46")}
        table[key] = dict(metrics=m, paired=ci)
        print(key, m["pure"], ci, flush=True)
    save(OUT/"validation.json", dict(grid=GRID, outer=[r[1] for r in runs],
                                    scale=scale(inputs("val400", folds), folds), table=table))


if __name__ == "__main__":
    main()
