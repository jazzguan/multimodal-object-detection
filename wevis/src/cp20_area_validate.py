"""CPU validation on fixed OOF predictions. Run once per named validation set."""
import argparse
import json
from pathlib import Path

import numpy as np

from cp20_area_rerank import rerank_area
from cp20_relstd import metrics
from cp20_relstd_cross import BASE, CP18A_DIR, REG, STAGE, merge, xclass_suppress
from pool_metrics import bootstrap, map_on
from run_cp20_cross import aligned, context, read_json, save

OUT = Path("runs/cp20-area")
GRIDS = {"vlm": [0., .05, .10, .15, .20, .25], "cross": [0., .03, .05, .06, .08, .10]}
ARCH = Path("../resultszip")


def predictions(tag, ids):
    if tag == "vlm":
        return read_json(STAGE/"vlm_v2a_split/fold0_val400.json")
    cp = xclass_suppress(read_json(CP18A_DIR/"fold0_val400_top150.json"), ids)[0]
    if tag == "cp18":
        return {n: [r for r in cp[n] if r[5] >= .03][:100] for n in ids}
    if tag == "36":
        audit = read_json(BASE/"quantile-audit.json")["val"]
        old = aligned(read_json(REG/"vlm_cp16a_a1flat/fold0_val.json"), ids, audit["source"], audit["target"])
        return merge(old, None, cp, ids, pure36=True)[0]
    calibrated = read_json(STAGE/"vlm_v2a_split_cp9/fold0_val400.json")
    tm = None if tag == "400" else read_json(REG/"teammate/fold0_val.json")
    return merge(calibrated, tm, cp, ids)[0]


def evaluate(tag):
    folds, scenes, sizes, gt = context()
    subsets = read_json(BASE/"ablation-doubleblind.json")["stems"]
    ids = sorted({"77": subsets["all_double_blind"], "29": subsets["unleaked_double_blind"]}.get(tag, folds))
    baseline = predictions(tag, ids)
    assert rerank_area(baseline, 0) == baseline
    grid = GRIDS["vlm" if tag in ("vlm", "cp18") else "cross"]
    if len(ids) < 400:
        grid = grid[:-1]
    fixed = {a: rerank_area(baseline, a) for a in grid}
    choices = []
    if len(ids) == 400 and tag != "cp18":
        groups = [[n for n in ids if folds[n] == f] for f in range(5)]
        inner = {a: [map_on(p, gt, group)["map50_95"] for group in groups] for a,p in fixed.items()}
        for f in range(5):
            scores = {a: float(np.mean([v for i,v in enumerate(values) if i != f])) for a,values in inner.items()}
            choices.append(max(scores, key=scores.get))
        save(OUT/(tag+"-cv.json"), dict(folds=folds, scenes=scenes, grid=grid, inner=inner, choices=choices))
        fixed["nested"] = {n: fixed[choices[folds[n]]][n] for n in ids}
    draws = {}
    report = {}
    for a,p in fixed.items():
        same = next((k for k in report if fixed[k] == p), None)
        if same is None:
            draws[a] = np.asarray(bootstrap(p, gt, scenes, return_draws=True))
            dashboard = metrics(p, gt, sizes["Train2000"])
        else:
            draws[a] = draws[same]
            dashboard = report[same]["metrics"]
        report[a] = dict(metrics=dashboard, ci95=np.percentile(draws[a]-draws[0.], [2.5,97.5]).tolist())
        if a == 0 and tag != "cp18":
            archived = (read_json(STAGE/"vlm_v2a_split/val-400.json")["metrics"] if tag == "vlm"
                        else read_json("runs/cp20-relstd/cross-validation.json")["400" if tag=="36" else tag]["metrics"]["36" if tag=="36" else "40_original"])
            canonical = json.loads(json.dumps(dashboard))
            assert all(canonical[k] == v for k,v in archived.items()), tag
        print(tag, a, dashboard["map50_95"], report[a]["ci95"], flush=True)
    if tag in ("36","400"):
        np.save(OUT/(tag+"-draws.npy"), [draws[0.], draws["nested"]])
    save(OUT/(tag+"-validation.json"), {str(k):v for k,v in report.items()})


def pooled(tag):
    """Select on pooled AP of four training folds, then score the untouched fifth."""
    folds, scenes, sizes, gt = context()
    ids = sorted(folds)
    baseline = predictions(tag, ids)
    grid = GRIDS["vlm" if tag == "vlm" else "cross"]
    fixed = {a: rerank_area(baseline, a) for a in grid}
    scores = []
    choices = []
    for f in range(5):
        fit = [n for n in ids if folds[n] != f]
        values = [map_on(fixed[a], gt, fit)["map50_95"] for a in grid]
        scores.append(values)
        choices.append(grid[int(np.argmax(values))])
    oof = {n: fixed[choices[folds[n]]][n] for n in ids}
    draws = np.array(bootstrap(oof, gt, scenes, return_draws=True))
    reference = np.array(bootstrap(baseline, gt, scenes, return_draws=True))
    np.save(OUT/(tag+"-pooled-draws.npy"), [reference, draws])
    save(OUT/(tag+"-pooled.json"), dict(grid=grid, choices=choices, fit_scores=scores,
         metrics=metrics(oof, gt, sizes["Train2000"]), ci95=np.percentile(draws-reference,[2.5,97.5]).tolist()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", choices=("vlm","400","77","29","36","cp18"))
    parser.add_argument("--pooled", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    (pooled if args.pooled else evaluate)(args.tag)
