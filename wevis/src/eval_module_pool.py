"""Evaluate aligned atom caches and write the two track decisions on CPU."""
import argparse
import hashlib
import json
import math
import os
import time
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from fuse_teammate import read_gt
from import_module import (check_meta, coverage, digest, inputs, manifests, predictions,
                           read_json, stats)
from pool_fusion import Fusion
from pool_metrics import bootstrap, dashboard, map_on


def grouped_folds(names, scenes):
    groups = defaultdict(list)
    for n in names:
        groups[scenes[n]].append(n)
    if len(groups) < 5:
        raise ValueError("need five distinct scenes")
    folds = [[] for _ in range(5)]
    for _, members in sorted(groups.items(), key=lambda item: (-len(item[1]), item[0])):
        min(folds, key=len).extend(members)
    return tuple(tuple(sorted(f)) for f in folds)


def greedy(modules, meta, score):
    if not modules:
        return {}
    # Fixed tie order: singleton, then additions, then same-family replacements.
    current = max(({m:1.} for m in sorted(modules)), key=score)
    best = score(current)
    while True:
        winner = current
        for m in sorted(set(modules)-current.keys()):
            family = meta[m]["backbone_family"]
            drops = [None]+[k for k in current if meta[k]["backbone_family"] == family]
            for drop in drops:
                for weight in (.5, 1., 1.5, 2.):
                    candidate = {k:v for k,v in current.items() if k != drop}
                    candidate[m] = weight
                    value = score(candidate)
                    if value > best + 1e-12:
                        winner, best = candidate, value
        if winner is current:
            return current
        current = winner


def audit(candidate, previous):
    def ratio(a,b):
        return a/b if a is not None and b else None
    def resolution_ratio(s):
        return ratio(s["mean_boxes_360p"], s["mean_boxes_1080p"])
    factor = ratio(candidate["mean_boxes"], previous["mean_boxes"])
    q = candidate["test1000_quantiles"]
    ref = previous["test1000_quantiles"]
    drift = {k: q[k]-ref[k] if None not in (q[k],ref[k]) else None for k in q}
    alerts = []
    if factor is None or abs(factor-1) > .15:
        alerts.append("mean_boxes")
    if q["q50"] is None or ref["q50"] is None or q["q50"] < .75*ref["q50"]:
        alerts.append("q50_collapse")
    return dict(passed=not alerts, alerts=alerts, previous=previous, candidate=candidate,
                mean_change=None if factor is None else factor-1, quantile_delta=drift,
                resolution_ratio=[resolution_ratio(previous),resolution_ratio(candidate)],
                class_count_delta=[a-b for a,b in zip(candidate["per_class"],previous["per_class"])])


def contribution(full, without):
    delta = full-without
    return dict(delta=delta, status="KEEP" if delta > 0 else "PRUNE_CANDIDATE")


def gate(metrics, baseline, loo, drift):
    def gain(key, strict=True):
        new, old = metrics[key], baseline.get(key)
        return None not in (new, old) and (new > old if strict else new >= old)
    small_ok = None not in (metrics["small_ap75"], baseline.get("small_ap75")) and metrics["small_ap75"] >= baseline["small_ap75"] - .003
    checks = dict(nested_gain=gain("map50_95"), common_and_micro=gain("common9") and gain("gt_weighted"),
                  guardrails=all(gain(k, False) for k in ("map75","360p")) and small_ok
                  and (metrics["light_ap"] or 0) >= .49,
                  loo_positive=bool(loo) and all(v["status"] == "KEEP" for v in loo.values()),
                  test1000=drift is not None and drift["passed"])
    return dict(submit=all(checks.values()), checks=checks)


class Evaluation:
    def __init__(self, meta, boxes, sizes, targets, scenes, opt):
        self.meta, self.boxes, self.sizes, self.targets = meta, boxes, sizes, targets
        self.scenes, self.opt = scenes, opt
        self.single_ci = {}
        self.folds = grouped_folds(sorted(targets), scenes)

    @lru_cache(maxsize=64)
    def fusion(self, train, reference):
        return Fusion(self.meta, self.boxes, self.sizes, self.opt, self.boxes, train, reference)

    def predict(self, config, train, names):
        if not config:
            return {n:[] for n in names}
        reference = self.reference(config)
        fusion = self.fusion(train if self.opt.align else (), reference)
        return {n:fusion.image(n, config) for n in names}

    def reference(self, config):
        return min(config, key=lambda m: (not self.meta[m]["paradigm"].startswith("vlm"), m))

    @lru_cache(maxsize=16384)
    def fold_score(self, weights, train, hold):
        boxes = self.predict(dict(weights), train, self.folds[hold])
        return map_on(boxes, self.targets, self.folds[hold])["map50_95"]

    def select(self, modules, folds):
        def score(config):
            weights = tuple(sorted(config.items()))
            scores = []
            for i in folds:
                train = tuple(n for j in folds if j != i for n in self.folds[j]) if self.opt.align else ()
                scores.append(self.fold_score(weights, train, i))
            return float(np.mean(scores))
        return greedy(modules, self.meta, score)

    @lru_cache(maxsize=64)
    def nested(self, modules):
        oof, choices = {}, []
        for i, held in enumerate(self.folds):
            inner = tuple(j for j in range(5) if j != i)
            config = self.select(modules, inner)
            train = tuple(n for j in inner for n in self.folds[j])
            oof.update(self.predict(config, train, held))
            choices.append(config)
        return oof, choices

    def evaluate(self, modules):
        oof, choices = self.nested(modules)
        metrics = dashboard(oof, self.targets, self.sizes)
        config = self.select(modules, tuple(range(5)))
        loo = {}
        for m in config:
            without, _ = self.nested(tuple(k for k in modules if k != m))
            reduced = map_on(without, self.targets, sorted(without))["map50_95"]
            loo[m] = contribution(metrics["map50_95"], reduced)
        single = next(iter(config))
        same_single = all(len(fold) == 1 and single in fold for fold in choices)
        ci = self.single_ci[single] if same_single and single in self.single_ci else bootstrap(oof,self.targets,self.scenes)
        return dict(modules=modules, config=config, nested=metrics, loo=loo, folds=choices, ci95=ci)


def atomic_json(path, data):
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False, encoding="utf-8") as f:
        json.dump(data, f, allow_nan=False)
    os.replace(f.name, path)


def load_registry(registry, scenes, sizes):
    meta, val, tests, oofs = {}, {}, {}, {}
    for p in sorted(registry.glob("*/meta.json")):
        m = read_json(p)
        check_meta(m)
        key = p.parent.name
        if m["module_id"] != key:
            raise ValueError(f"{p}: module_id mismatch")
        meta[key] = m
        for name, store in (("fold0_val",val),("test1000",tests),("oof_2000",oofs)):
            file = p.parent/(name+".json")
            if name == "oof_2000" and m["split_alignment"] != "cp6_5fold_oof":
                if file.exists():
                    raise ValueError(f"unexpected {file}")
                continue
            if digest(file) != m["sha256"][file.name]:
                raise ValueError(f"{file}: SHA256 mismatch")
            store[key] = predictions(file)
            coverage(m, store[key], name, scenes, sizes)
        if key in oofs and any(oofs[key][n] != rows for n, rows in val[key].items()):
            raise ValueError("OOF and fold0 cache mismatch")
        for field,value in stats(tests[key],sizes["Test1000"]).items():
            if m[field] != value:
                raise ValueError(f"{p}: {field} mismatch")
    return meta, val, tests, oofs


def run(args):
    start = time.monotonic()
    groups, sizes = manifests(args.data, args.groups, args.split)
    meta, val, tests, oofs = load_registry(args.registry, groups, sizes)
    modules = sorted(args.modules or meta)
    quarantined = [m for m in modules if meta[m]["split_alignment"] == "tm_unaligned_29db"]
    modules = [m for m in modules if m not in quarantined]
    if not modules:
        raise ValueError("no CP6-aligned modules")
    boxes = oofs if args.oof else val
    if set(modules)-boxes.keys():
        raise ValueError("some modules lack aligned OOF caches")
    names = sorted(boxes[modules[0]])
    targets = {n:read_gt(args.data/"Train2000"/"labels"/(n+".txt")).astype(np.float32).astype(float)
               for n in names}
    scenes = {n:groups[n]["scene_group"] for n in names}
    engine = Evaluation(meta, boxes, sizes["Train2000"], targets, scenes, args)
    report = dict(quarantined={m:stats(tests[m], sizes["Test1000"]) for m in quarantined},
                  single={}, tracks={}, outer_folds=engine.folds)
    for m in modules:
        raw = engine.predict({m:1.}, tuple(names), names)
        scores = [r[5] for rows in raw.values() for r in rows]
        status = "empty" if not scores else "constant" if min(scores) == max(scores) else "ok"
        engine.single_ci[m] = bootstrap(raw, targets, scenes)
        report["single"][m] = dict(ci95=engine.single_ci[m], metrics=dashboard(raw,targets,sizes["Train2000"]),
                                   validation_score_status=status,
                                   validation_quantiles=np.percentile(scores, [10,25,50,75,90,99]).tolist() if scores else [],
                                   test1000_quantiles=meta[m]["test1000_quantiles"])
    board_path = args.registry/"leaderboard.json"
    board = read_json(board_path) if board_path.exists() else {}
    protocol = dict(version=1, oof=args.oof, align=args.align, iou_thr=args.iou_thr,
                    w_det=args.w_det,w_vlm=args.w_vlm,box_det_mult=args.box_det_mult,
                    groups=digest(args.groups))
    context = hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
    tracks = board.setdefault(context, dict(protocol=protocol, A=[], B=[]))
    decisions = {}
    memo = {}
    for track, pool in (("A",[m for m in modules if meta[m]["paradigm"].startswith("vlm")]),
                        ("B",modules)):
        if not pool:
            continue
        key = tuple(pool)
        if key not in memo:
            entry = engine.evaluate(key)
            config = entry["config"]
            fusion = Fusion(meta, tests, sizes["Test1000"], args, boxes, names, engine.reference(config))
            final = {n:fusion.image(n, config) for n in sorted(sizes["Test1000"])}
            memo[key] = entry, stats(final,sizes["Test1000"]), final
        entry, distribution, final = memo[key]
        previous = tracks[track][0] if tracks[track] else None
        if args.baseline:
            m = args.baseline
            if m not in boxes or meta[m]["split_alignment"] == "tm_unaligned_29db":
                raise ValueError("baseline must be CP6 aligned")
            if track == "B" or meta[m]["paradigm"].startswith("vlm"):
                baseline_oof, _ = engine.nested((m,))
                ref = Fusion(meta,tests,sizes["Test1000"],args,boxes,names,m)
                baseline_test = {n:ref.image(n,{m:1.}) for n in sizes["Test1000"]}
                previous = dict(config={m:1.},nested=dashboard(baseline_oof,targets,sizes["Train2000"]),
                                distribution=stats(baseline_test,sizes["Test1000"]))
        drift = audit(distribution,previous["distribution"]) if previous else None
        decision = gate(entry["nested"], previous["nested"] if previous else {}, entry["loo"], drift)
        decisions[track] = dict(**decision, config=entry["config"], baseline=previous["config"] if previous else None)
        report["tracks"][track] = dict(**entry, audit=drift,
                                       baseline_metrics=previous["nested"] if previous else None)
        record = dict(**entry,distribution=distribution)
        tracks[track] = [r for r in tracks[track] if list(r["modules"]) != list(pool)]
        tracks[track].append(record)
        tracks[track].sort(key=lambda r:-r["nested"]["map50_95"])
        atomic_json(args.registry/f"track_{track}_test1000.json", final)
    report["seconds"] = time.monotonic()-start
    atomic_json(args.registry/"evaluation.json", report)
    atomic_json(board_path, board)
    atomic_json(args.registry/"submit_gate.json",dict(submit=any(d["submit"] for d in decisions.values()),
                                                    tracks=decisions))
    print(json.dumps(dict(seconds=report["seconds"],tracks=decisions)))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    inputs(cli)
    cli.add_argument("--modules", nargs="+")
    cli.add_argument("--baseline")
    cli.add_argument("--oof", action="store_true")
    cli.add_argument("--align", action="store_true")
    for name, default in (("iou-thr",.65),("w-vlm",1.),("w-det",1.),("box-det-mult",1.)):
        cli.add_argument("--"+name,type=float,default=default)
    args = cli.parse_args()
    if not 0 < args.iou_thr <= 1 or not all(math.isfinite(v) and v > 0 for v in
                                            (args.w_vlm,args.w_det,args.box_det_mult)):
        cli.error("invalid fusion options")
    lock = args.registry/".evaluation.lock"
    lock.open("x").close()
    try:
        run(args)
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()
