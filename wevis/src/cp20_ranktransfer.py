"""Frozen #40 WBF provenance and scene-held-out rank transfer. CPU only."""

import gzip
import json
from itertools import product
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from cp20_area_package import ARCH, parse, payload, quantize_and_package
from cp20_area_rerank import rerank_area
from cp20_relstd_cross import (
    BASE,
    CP18A_DIR,
    REG,
    frozen,
    frozen_refine,
    merge,
    power_filter,
    xclass_suppress,
)
from cp20_vlmleg_area import calibrated, dashboard, raw_vlm
from pool_metrics import bootstrap, map_on
from run_cp20_cross import CP14, aligned, context, knots, read_json, save

OUT = Path("runs/cp20-ranktransfer")
GRID = {
    f"{mode}-{k}-{lam}": (mode, k, lam)
    for mode, k, lam in product(("A1", "A1post", "A2"), (32, 128), (0.5, 0.75, 1.0))
}


def area(r, alpha):
    return (min(0.25, max(0.0001, r[3] * r[4])) / 0.25) ** alpha


def transfer(trace, mapped, mode, lam, three, *, order=None):
    result = {}
    for n, scores in mapped.items():
        rows = []
        for g in trace[n][:100]:
            r = g["fused"]
            i = g["vlm_row_id"]
            s = r[5]
            if i is not None:
                s += lam * (0.5 if three else 0.75) * (scores[i] - g["sources"]["vlm"][5])
            if mode == "A1post" or (mode == "A2" and i is None):
                s *= area(r, 0.05)
            assert 0 < s <= 1
            rows.append([*r[:5], s])
        ids = sorted(range(len(rows)), key=lambda i: -rows[i][5])
        if order is not None:
            order[n] = ids
        result[n] = [rows[i] for i in ids]
    return result


def load(split):
    folds, scenes, sizes, gt = context()
    test = split == "test"
    sets = read_json(BASE / "ablation-doubleblind.json")["stems"]
    ids = sorted(
        {
            "400": folds,
            "77": sets["all_double_blind"],
            "29": sets["unleaked_double_blind"],
            "test": sizes["Test1000"],
        }[split]
    )
    raw = raw_vlm("39", test)
    vlm = calibrated("39", ids, test)
    cp0 = read_json(CP18A_DIR / ("test1000_3fold.json" if test else "fold0_val400_top150.json"))
    cp, hits = xclass_suppress({n: [[*r, i] for i, r in enumerate(cp0[n])] for n in ids}, ids)
    tm = (
        None
        if split == "400"
        else read_json(REG / "teammate" / ("test1000.json" if test else "fold0_val.json"))
    )
    base, masks = merge(vlm, tm, cp, ids)
    names = ["vlm", "cp18"] if tm is None else ["vlm", "tm", "cp18"]
    weights = (1.5, 0.5) if tm is None else (1.5, 1.0, 0.5)
    inputs = {"vlm": vlm, "cp18": power_filter(cp, ids, 1.4, 0.05)}
    if tm is not None:
        inputs["tm"] = power_filter(tm, ids, 1.0, 0.013)
    trace = {}
    for n in ids:
        groups = []
        parts = [inputs[k][n] for k in names]
        frozen_refine(parts, weights, base[n], trace=groups)
        original = {"vlm": raw[n], "cp18": cp0[n], "tm": tm[n] if tm else []}
        indices = {
            "vlm": list(range(len(raw[n]))),
            "tm": [i for i, r in enumerate(original["tm"]) if r[5] >= 0.013],
            "cp18": [r[6] for r in cp[n] if r[5] >= 0.05],
        }
        index = {id(row): i for k in names for row, i in zip(inputs[k][n], indices[k], strict=True)}
        trace[n] = []
        for j, (score, box, _, members) in enumerate(groups):
            sources = {names[s]: r for s, (r, _) in members.items()}
            row_ids = {k: index[id(r)] for k, r in sources.items()}
            orig = {k: original[k][i] for k, i in row_ids.items()}
            assert all(r[:5] == orig[k][:5] for k, r in sources.items()), (n, sources, orig)
            fused = [*box, score]
            if j < 100:
                assert fused == base[n][j] and sum(1 << s for s in members) == masks[n][j]
            trace[n].append(
                dict(
                    cluster_id=j,
                    fused=fused,
                    sources=sources,
                    original=orig,
                    vlm_row_id=row_ids.get("vlm"),
                    tm_row_id=row_ids.get("tm"),
                    cp18_row_id=row_ids.get("cp18"),
                )
            )
    with gzip.open(OUT / f"{split}-trace.json.gz", "wt", encoding="utf8", compresslevel=2) as f:
        json.dump(trace, f, allow_nan=False)
    identity = transfer(trace, {n: [r[5] for r in raw[n]] for n in ids}, "A1", 0.0, tm is not None)
    assert identity == base
    save(
        OUT / f"{split}-identity.json",
        dict(images=len(ids), xclass_hits=hits, kept=sum(map(len, base.values()))),
    )
    if test:
        quantize_and_package(
            (OUT / "identity").resolve(),
            identity,
            sizes["Test1000"],
            read_json(BASE / "results-summary.json")["audit_vs_cp14b"]["candidate"],
        )
        with ZipFile(ARCH / "feat-cp20-final-ensemble-22f5cf6/cp20i/results.zip") as z, ZipFile(
            OUT / "identity/results.zip"
        ) as rebuilt:
            assert len(z.namelist()) == len(rebuilt.namelist()) == 1000
            assert set(z.namelist()) == set(rebuilt.namelist()) == {n + ".txt" for n in ids}
            assert all(z.read(n) == rebuilt.read(n) for n in z.namelist())
            published = parse(z)
        with ZipFile(ARCH / "feat-cp20-final-ensemble-2a101f8/cp20k/results.zip") as z:
            assert all(
                payload(rows) == z.read(n + ".txt") for n, rows in rerank_area(published, 0.05).items()
            )
        print("1000 exact #40 and #41", hits)
    else:
        save(OUT / f"{split}-no-xclass.json", merge(vlm, tm, cp0, ids)[0])
    return trace, base


def read_trace(split):
    with gzip.open(OUT / f"{split}-trace.json.gz", "rt") as f:
        return json.load(f)


def fit_cdf(u, target, fit, k):
    # Reserve both physical endpoints. Keep empirical extrema as well.
    fixed = [0.10, 0.25, 0.50, 0.75, 0.90, 0.99]
    q = np.linspace(0, 1, k)
    for p in fixed:
        q[1 + np.argmin(abs(q[1:-1] - p))] = p
    if len(np.unique(q)) != k or not set(fixed).issubset(q):
        raise ValueError("Duplicate percentiles")
    pairs = np.array(
        [np.r_[0.0, np.quantile([r[5] for n in fit for r in src[n]], q), 1.0] for src in (u, target)]
    )
    if not np.isfinite(pairs).all() or (np.diff(pairs) <= 0).any():
        raise ValueError("CDF must be strictly increasing on [0,1]")
    return pairs.tolist()


def project(u, names, nodes):
    return {n: np.interp([r[5] for r in u[n]], *nodes).tolist() for n in names}


def pure(u, values):
    return {n: [[*r[:5], s] for r, s in zip(u[n], scores, strict=True)] for n, scores in values.items()}


def evaluate_a(strict=False):
    dest = OUT / "refit" if strict else OUT
    dest.mkdir(exist_ok=True)
    folds, scenes, sizes, gt = context()
    names = sorted(folds)
    raw = raw_vlm("39")
    u = {n: [[*r[:5], r[5] * area(r, 0.2)] for r in raw[n]] for n in names}
    anchor = read_json(CP14 / "calibration-val.json")
    target = {Path(n).stem: r for n, r in zip(anchor["names"], anchor["cp9"], strict=True)}
    hist = calibrated("39", names)
    report = dict(raw42=map_on(u, gt, names)["map50_95"], target=knots(hist, names).tolist())
    assert round(report["raw42"] * 100, 2) == 53.35
    cache = {}

    def train(fit, k):
        key = (tuple(fit), k)
        if key not in cache:
            scale = aligned(raw, fit, *frozen(raw, target, fit)) if strict else hist
            cache[key] = fit_cdf(u, scale, fit, k)
        return cache[key]

    groups = [[n for n in names if folds[n] == i] for i in range(5)]
    blind = {scenes[n] for n in read_trace("77")}
    clean = [n for n in names if scenes[n] not in blind]
    mapped = {}
    blind_values = {}
    for k in (32, 128):
        # Full fold fit is used only for inference and an in-sample monotonicity check.
        nodes = train(names, k)
        save(dest / f"frozen-{k}.json", nodes)
        mapped[k] = {}
        for i, g in enumerate(groups):
            fit = [n for n in names if folds[n] != i]
            mapped[k].update(project(u, g, train(fit, k)))
        blind_values[k] = project(u, [n for n in names if scenes[n] in blind], train(clean, k))
        full = pure(u, project(u, names, nodes))
        oof = pure(u, mapped[k])
        assert map_on(full, gt, names) == map_on(u, gt, names)
        assert all(map_on(oof, gt, g) == map_on(u, gt, g) for g in groups)
        report[str(k)] = dict(
            full=map_on(full, gt, names)["map50_95"],
            oof=map_on(oof, gt, names)["map50_95"],
            full_q=knots(full, names).tolist(),
            oof_q=knots(oof, names).tolist(),
        )
    save(dest / "pure.json", report)
    trace = read_trace("400")
    choices = []
    inner = []
    for i in range(5):
        fit = [n for n in names if folds[n] != i]
        values = {32: {}, 128: {}}
        for j, g in enumerate(groups):
            if i == j:
                continue
            train_ids = [n for n in fit if folds[n] != j]
            for k in values:
                values[k].update(project(u, g, train(train_ids, k)))
        scores = {
            key: map_on(transfer(trace, values[k], mode, lam, False), gt, fit)["map50_95"]
            for key, (mode, k, lam) in GRID.items()
        }
        inner.append(scores)
        choices.append(max(scores, key=scores.get))
        print(i, choices[-1])
    for split in ("400", "77", "29"):
        trace = read_trace(split)
        ids = sorted(trace)
        base = {n: [g["fused"] for g in trace[n][:100]] for n in ids}
        preds = {
            "40": base,
            "41": rerank_area(base, 0.05),
            "skipXC": read_json(OUT / f"{split}-no-xclass.json"),
        }
        for key, (mode, k, lam) in GRID.items():
            values = mapped[k] if split == "400" else blind_values[k]
            preds[key] = transfer(trace, {n: values[n] for n in ids}, mode, lam, split != "400")
        if split == "400":
            preds["nested"] = {n: preds[choices[folds[n]]][n] for n in ids}
            save(dest / "selection.json", dict(choices=choices, inner=inner))
        results = {}
        historical = read_json(Path("runs/cp20-area") / f"{split}-validation.json")
        for key, p in preds.items():
            m = dashboard(p, gt, sizes["Train2000"])
            if key in ("40", "41"):
                ref = historical["0.0" if key == "40" else "0.05"]["metrics"]
                assert all(json.loads(json.dumps(m))[a] == b for a, b in ref.items())
            results[key] = m
            print(
                split,
                key,
                *(
                    round(m[f] * 100, 4)
                    for f in ("map50_95", "map75", "small_ap75", "360p", "light_ap")
                    if m[f] is not None
                ),
            )
        save(dest / f"{split}-A.json", results)
        if split == "400":
            best = max(GRID, key=lambda x: results[x]["map50_95"])
            ref = np.load("runs/cp20-area/400-draws.npy")[0]
            for key in dict.fromkeys(["nested", best, max(choices, key=choices.count)]):
                d = bootstrap(preds[key], gt, scenes, return_draws=True)
                results[key]["delta_ci"] = np.percentile(d - ref, [2.5, 97.5]).tolist()
            save(dest / f"{split}-A.json", results)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    for split in ("400", "77", "29", "test"):
        load(split)
    evaluate_a()
    evaluate_a(strict=True)
