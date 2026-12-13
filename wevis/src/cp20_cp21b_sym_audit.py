"""Audit the unique Fold 0 gate winner against #44 and #45."""
from zipfile import ZipFile

import numpy as np

from cp20_area_package import parse
from cp20_cp21a import context
from cp20_cp21a_package import package
from cp20_cp21b import OUT as PREVIOUS
from cp20_cp21b_sym import (GRID, OLD, OUT, REG, Pool, aligned, cp_input, inputs,
                            predict, read_json, rescale, save)


def eligible(row, baseline):
    m = row["metrics"]
    p = m["pure"]
    return (p["map50_95"] >= .544 and row["paired"]["44"][0] > 0
            and p["sign_ap75"] >= .35 and p["small_ap75"] >= .22
            and m["clean"]["map50_95"] >= baseline["metrics"]["clean"]["map50_95"]
            and m["400"]["map50_95"] >= .5625 and m["29"]["map50_95"] >= .632)


def quantiles(path):
    with ZipFile(path) as z:
        assert len(set(z.namelist())) == len(z.namelist()) == 1000 and z.testzip() is None
        rows = parse(z)
    return np.quantile([r[5] for rr in rows.values() for r in rr], [.1,.25,.5,.75,.9,.99]).tolist()


def main():
    report = read_json(OUT/"validation.json")
    table = report["table"]
    winner, = [k for k in GRID if eligible(table[k], table["44"])]
    w, adjust = GRID[winner]
    cal = read_json(OLD/"calibration.json")["knots"]["s"]
    recipe = dict(winner=winner, point=[w,w], scale=report["scale"] if adjust else 1.,
                  calibration=cal, vlm_alpha=.2, cross_alpha=.05)
    save(OUT/"lock.json", recipe)
    sizes = context()[2]["Test1000"]
    ids = sorted(sizes)
    data = inputs("test1000", ids)
    if adjust:
        data.update(rescale(data, recipe["scale"]))
    raw, atoms = predict(Pool(sizes, data, True), ids, 5, recipe["point"])
    leg = aligned(raw, ids, cal["source"], cal["target"])
    tm, cp = read_json(REG/"teammate/test1000.json"), cp_input(ids, True)
    dist = {}
    failed = []
    for key, name in (("r","vlm"), ("s","3way")):
        folder = OUT/name
        anchor = OLD/("cp20"+key)/"results.zip"
        result = package(key, sizes, raw, atoms, leg, tm, cp, folder=folder,
                         anchor=anchor, recipe=recipe)
        dist[name] = [quantiles(p) for p in (anchor, PREVIOUS/"packages"/name/"results.zip",
                                              folder/"results.zip")]
        # A nearby raw box is not a vote in the fused cluster.
        singles = [dict(label=k, **r) for k, rows in result["rare"].items()
                   for r in rows if r["entered"] and len(r["source"]) == 1]
        result["single_entries"] = singles
        result["legacy_rare_pass"] = result["gates"]["rare"]
        result["gates"]["rare"] &= not singles
        save(folder/"audit.json", result)
        print("Strict gates", name, result["gates"], singles, flush=True)
        if not all(result["gates"].values()):
            failed.append(name)
    save(OUT/"quantiles.json", dist)
    if failed:
        raise SystemExit("Review failed gates: "+", ".join(failed))


if __name__ == "__main__":
    main()
