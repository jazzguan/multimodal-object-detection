"""Reproduce CP21a, evaluate held-out predictions and freeze the deployable recipe."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from cp20_cp21b_markdown import render
from cp20_cp21b import (context, OUT, INPUT, VIEWS, GRID, ALPHAS, Pool, inputs, predict,
                        read_json, save, rerank_area, BASE)
from cp20_cp21a import OUT as OLD, REG, cp_input, aligned, dashboard
from cp20_cp21a_validate import cross, DET
from cp20_cp18a_3fold import rank_gates
from cp20_vlmleg_audit import source_ranks
from pool_metrics import bootstrap
from metrics import _corners


def measure(p, gt, sizes, scenes):
    m = dashboard(p, gt, sizes)
    draws = np.array(bootstrap(p, gt, scenes, per_class=True))
    return m, dict(map50_95=np.nanmean(draws, axis=1),
                   noTri=np.nanmean(draws[:, :11], axis=1),
                   noC7=np.nanmean(np.delete(draws, 7, axis=1), axis=1),
                   **{str(c): draws[:, c] for c in range(12)})


def interval(d):
    valid = d[np.isfinite(d)]
    return np.percentile(valid, [2.5, 97.5]).tolist() if len(valid) else None


def errors(p, gt, sizes):
    # Same-class best IoU, independent for each GT, not greedy AP assignment.
    counts = {k: [0, 0, 0] for k in ("all", "small", "360p", "1080p")}
    for n, rr in p.items():
        rows = np.array(rr).reshape(-1, 6)
        for r in gt[n]:
            a = _corners(r[None])[0]
            b = _corners(rows[rows[:, 0] == r[0]])
            inter = (np.minimum(a[2:], b[:, 2:])-np.maximum(a[:2], b[:, :2])).clip(0).prod(1)
            best = (inter/(r[3]*r[4]+(b[:, 2:]-b[:, :2]).prod(1)-inter)).max(initial=0.)
            keys = ["all", "360p" if sizes[n][0] <= 700 else "1080p"]
            if r[3]*r[4]*np.prod(sizes[n]) <= 1024:
                keys.append("small")
            for k in keys:
                counts[k][int(best >= .5)+int(best >= .75)] += 1
    return counts


def main():
    folds, scenes, sizes, gt, clean = context()
    ids = sorted(folds)
    data = inputs("val400", ids)
    pool = Pool(sizes, data)
    ref = read_json(OLD/"validation.json")
    selection = read_json(OUT/"selection.json")
    source = read_json(INPUT/"val-400.json")
    views = {}
    for v, expected in source["views"].items():
        m = dashboard(data["b_"+v], gt, sizes)
        assert all(m[k] == expected[k] for k in ("map50", "map75", "map50_95"))
        assert {str(i): v for i, v in m["per_class"].items()} == expected["per_class"]
        views[v] = m
    sets = read_json(BASE/"ablation-doubleblind.json")["stems"]
    groups = {"400": ids, "77": sorted(sets["all_double_blind"]), "29": sorted(sets["unleaked_double_blind"])}
    assert all(len(v) == int(k) for k, v in groups.items())
    # Selection on the scene complement only. Never use the TM scores to choose an arm.
    prune, point = max(((d, r) for d in (False, True) for r in selection[str(d)]["grid"]),
                       key=lambda item: item[1]["clean"])
    point = point["point"]
    old = read_json(OLD/"raw.json")
    old_choices = read_json(OLD/"selection.json")
    cp, tm = cp_input(ids), read_json(REG/"teammate/fold0_val.json")
    cal = read_json(OLD/"calibration.json")["knots"]["s"]
    vlm = {"44": rerank_area(old, .2)}
    strict = {"old": {}, "new": {}, "blind": {}}
    raw, two_way, area_choices = {}, {}, []
    for f in range(5):
        hold = [n for n in ids if folds[n] == f]
        assert pool.predict(hold, f, (1., 1.))[0] == {n: old[n] for n in hold}
        before = pool.predict(hold, f, old_choices["grid"][old_choices["choices"][f]])[0]
        vlm.setdefault("44nested", {}).update(rerank_area({n: before[n] for n in hold}, .2))
        for d in (False, True):
            for mode in ("fixed", "tuned"):
                i, a = selection[str(d)][mode][f]
                p = predict(pool, ids, f, GRID[i], d)[0]
                tag = ("prune_" if d else "")+mode
                vlm.setdefault(tag, {}).update(rerank_area({n: p[n] for n in hold}, ALPHAS[a]))
                if mode == "fixed" and not d:
                    for key, leg in (("old", before), ("new", p)):
                        strict[key].update(aligned(leg, hold, cal["source"], cal["target"]))
                    # Independently select post-WBF area power for the no-TM arm.
                    fit = [n for n in ids if folds[n] != f]
                    source = aligned(p, ids, cal["source"], cal["target"])
                    prediction = cross(source, None, cp, ids, DET["s"])[0]
                    scores = [dashboard(rerank_area({n: prediction[n] for n in fit}, alpha), gt, sizes)["map50_95"]
                              for alpha in (.05, .06)]
                    alpha = .06 if scores[1] > scores[0] else .05
                    area_choices.append(dict(scores=scores, alpha=alpha))
                    two_way.update(rerank_area({n: prediction[n] for n in hold}, alpha))
        blind_drop = max((False, True), key=lambda d: max(selection[str(d)]["blind"][f]))
        blind = selection[str(blind_drop)]["blind"][f]
        blind_point = GRID[max(range(len(blind)), key=blind.__getitem__)]
        held_raw = predict(pool, hold, f, blind_point, blind_drop)[0]
        strict["blind"].update(aligned(held_raw, hold, cal["source"], cal["target"]))
        for tag, vv in [("lock", VIEWS), ("merged", ("merged",))]+[
                ("minus_"+v, tuple(i for i in VIEWS if i != v)) for v in VIEWS]:
            p = predict(pool, hold, f, point, prune, vv)[0]
            if tag == "lock":
                raw.update(p)
            vlm.setdefault(tag, {}).update(rerank_area(p, .2))
    print("lock", point, prune, flush=True)
    runs = {"vlm": vlm}
    audits = {}
    for tag, names in groups.items():
        runs[tag] = {}
        audits[tag] = {}
        teammate = None if tag == "400" else tm
        for key, v, leg, a in (
            ("45", old, aligned(old, names, cal["source"], cal["target"]), .05),
            ("lock", raw, aligned(raw, names, cal["source"], cal["target"]), .05),
            ("a06", raw, aligned(raw, names, cal["source"], cal["target"]), .06),
            ("old_nested", old, strict["old"], .05), ("nested", raw, strict["new"], .05),
            ("blind", raw, strict["blind"], .05)):
            p, masks = cross(leg, teammate, cp, names, DET["s"])
            q = runs[tag][key] = rerank_area(p, a)
            if key.endswith("nested") or key == "blind":
                continue
            for n in names:
                scores = [rerank_area({n: [r]}, a)[n][0][5] for r in p[n]]
                masks[n] = [masks[n][i] for i in sorted(range(len(scores)), key=lambda j: -scores[j])]
            sources = dict(vlm=v)
            if teammate:
                sources["tm"] = tm
            sources["cp18a"] = cp
            audit = rank_gates(q, v, leg, teammate or dict.fromkeys(names, []), cp, w_tm=float(bool(teammate)))
            audit["leaders"] = source_ranks(runs[tag]["45"], q, masks, list(sources), sources)
            audits[tag][key] = audit
    runs["400"]["nested_area"] = two_way
    report = dict(views=views, folds=folds, scenes=scenes, selection=selection, grid=GRID,
                  alphas=ALPHAS, clean=clean, area_choices=area_choices,
                  recipe=dict(point=point, prune=prune, calibration=cal, vlm_alpha=.2, cross_alpha=.05),
                  errors={k: errors(vlm[k], gt, sizes) for k in ("44", "lock")},
                  audits=audits, results={}, max_error={})
    with ProcessPoolExecutor(10) as workers:
        jobs = {(tag, k): workers.submit(measure, p, gt, sizes, scenes)
                for tag, variants in runs.items() for k, p in variants.items()}
        for tag, variants in runs.items():
            results = report["results"][tag] = {}
            for k in variants:
                m, draws = jobs[tag, k].result()
                anchor_key = "44" if tag == "vlm" else "45"
                if k in ("44", "44nested", "45"):
                    control = ref[tag][{"44": "r", "44nested": "nested", "45": "s"}[k]]["metrics"]
                    assert {str(i): v for i, v in m["per_class"].items()} == control["per_class"]
                    err = max(abs(m[field]-value) for field, value in control.items()
                              if field != "per_class" and value is not None)
                    report["max_error"][tag+"/"+k] = err
                    assert err == 0, (tag, k, err)
                paired = {}
                for b in variants:
                    other = jobs[tag, b].result()[1]
                    paired[b] = {field: interval(d-other[field]) for field, d in draws.items()}
                results[k] = dict(metrics=m, ci={field: interval(d) for field, d in draws.items()}, paired=paired)
                print(tag, k, m["map50_95"], m["noTri"], paired[anchor_key]["map50_95"], flush=True)
    save(OUT/"report.json", report)
    render(read_json(OUT/"report.json"))


if __name__ == "__main__":
    main()
