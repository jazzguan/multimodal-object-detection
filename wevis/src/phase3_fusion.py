"""Replay CP9's original member caches and measure one incremental candidate on Fold 0."""
from pathlib import Path

from compare_vlm import heldout, write_json
from data import _read_labels
from metrics import evaluate_map
from run_cp7a import load
from run_cp9 import fusion, source
from submission_zip import package


def baseline(split, names):
    cp9 = Path("runs/cp9")
    recipe = load(cp9 / "val-400.json")
    infer = load(Path("runs/cp7a/selected.json"))
    rl = load(Path("runs/cp8b/selected.json"))
    selected = Path("runs/cp8b" if rl["improved"] else "runs/cp8a")
    gray = selected / load(selected / "selected.json")["name"] if split == "val" else selected
    roots = {"gray": gray, **{key: cp9/key/("fold0" if split == "val" else "full")
                             for key in ("pseudocolor", "wevis4")}}
    return [source(roots[key], split, names, infer) for key in recipe["models"]], recipe["weights"]


def evaluate(root, parents, weights, candidate, names, targets, tier, gain):
    anchor = evaluate_map(fusion(parents, weights, names)[0], targets)
    if len(parents) == 3 and abs(anchor["map50_95"] - load(Path("runs/cp9/val-400.json"))["metrics"]["map50_95"]) > 1e-6:
        raise ValueError("Could not reproduce CP9 on Fold 0")
    single = evaluate_map(candidate[0], targets)
    grid = []
    for weight in (.25, .5, 1., 2.):
        boxes, summary = fusion([*parents, candidate], [*weights, weight], names)
        grid.append(dict(weight=weight, metrics=evaluate_map(boxes, targets), **summary))
    best = max(grid, key=lambda item: item["metrics"]["map50_95"])
    improvement = best["metrics"]["map50_95"] - anchor["map50_95"]
    passed = single["map50_95"] >= tier and improvement > 0 and improvement >= gain
    result = dict(anchor=anchor, single=single, comparisons=grid, weight=best["weight"],
                  gain=improvement, passed=passed, tier=tier, required_gain=gain)
    write_json(root / "ablation.json", result)
    write_json(root / "val-400.json", dict(fold=0, **best))
    return result


def package_selected(root, parents, weights, names):
    output, summary = fusion(parents, weights, names)
    if summary["parse_errors"] or summary["token_limit_replies"]:
        raise ValueError(f"Incomplete or invalid predictions: {root}")
    records = [dict(name=n, predictions=p, ranking_scores=[b[5] for b in p], parse_error=None)
               for n,p in zip(names, output, strict=True)]
    package(names, records, root / "results.zip")
    write_json(root / "results-summary.json", summary)
