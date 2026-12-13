"""CPU-only CP9 VLM-leg transforms, fixed dashboards and scene-nested selection."""
import argparse
import math
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np

from cp20_area_rerank import rerank_area
from cp20_relstd import metrics
from cp20_relstd_cross import BASE, CP18A_DIR, REG, STAGE, frozen, merge, xclass_suppress
from pool_metrics import bootstrap, map_on
from run_cp20_cross import CP14, aligned, context, read_json, save

OUT = Path("runs/cp20-vlmleg")
A = list(product((0., .10, .12, .15, .18), (.01, .02, .05)))
B = list(product((0., .10, .15, .20), (.02, .05, .25)))


def transform(pred, alpha, a_ref, amin, amax, max_score):
    if not all(map(math.isfinite, (alpha, a_ref, amin, amax, max_score))) or not (
        0 < amin <= amax and a_ref > 0 and alpha >= 0 and 0 < max_score <= 1
    ):
        raise ValueError("Invalid area scaling parameters")
    result = {}
    scores = []
    hits = []
    for name, rows in pred.items():
        output = []
        for row in rows:
            if len(row) != 6 or not all(map(math.isfinite, row)) or not 0 <= row[5] <= 1:
                raise ValueError(f"Invalid prediction in {name}")
            area = min(amax, max(amin, row[3] * row[4]))
            score = row[5] * (area / a_ref) ** alpha
            clipped = bool(alpha != 0 and score > max_score)
            scores.append(score)
            hits.append(clipped)
            output.append([*row[:5], max_score if clipped else score])
        result[name] = output
    head = np.asarray(scores) >= np.quantile(scores, .99) if scores else np.array([], bool)
    clips = np.asarray(hits, bool)
    return result, dict(total=len(scores), clipped=sum(hits), rate=sum(hits)/max(1,len(hits)),
                        head_count=int(head.sum()), head_clipped=int(clips[head].sum()),
                        head_rate=float(clips[head].mean()) if head.any() else 0.)


def scale_vlm_leg(pred, alpha, a_ref, amin=1e-4, amax=.25, max_score=.999999):
    """Copy rows in original order and scale only VLM confidences after CP9 calibration."""
    return transform(pred, alpha, a_ref, amin, amax, max_score)[0]


def scaled(pred, point):
    return transform(pred, *point, 1e-4, .25, .999999)


def key(point):
    return f"{point[0]:.2f}-{point[1]:.2f}"


def raw_vlm(source, test=False):
    if source == "39":
        return read_json(STAGE/"vlm_v2a_split"/("test1000.json" if test else "fold0_val400.json"))
    return read_json(REG/"vlm_cp16a_a1flat"/("test1000.json" if test else "fold0_val.json"))


def calibrated(source, ids, test=False):
    if source == "39":
        return read_json(STAGE/"vlm_v2a_split_cp9"/("test1000.json" if test else "fold0_val400.json"))
    audit = read_json(BASE/"quantile-audit.json")["test" if test else "val"]
    return aligned(raw_vlm(source,test), ids, audit["source"], audit["target"])


def cp_input(ids, test=False):
    filename = "test1000_3fold.json" if test else "fold0_val400_top150.json"
    return xclass_suppress(read_json(CP18A_DIR/filename), ids)[0]


def dashboard(pred, gt, sizes):
    m = metrics(pred, gt, sizes)
    m["noC7"] = float(np.mean([v["ap"] for c,v in m["per_class"].items() if c != 7 and v]))
    return m


def validation(split, source, strict_fixed=False, two_way=False):
    folds, scenes, sizes, gt = context()
    subsets = read_json(BASE/"ablation-doubleblind.json")["stems"]
    ids = sorted({"77": subsets["all_double_blind"], "29": subsets["unleaked_double_blind"]}.get(split, folds))
    cp = cp_input(ids)
    tm = None if split=="400" or two_way else read_json(REG/"teammate/fold0_val.json")
    grid = sorted(set((A+B if source=="39" else B) if split=="400" else A))
    vlm = calibrated(source, ids)
    if two_way:
        grid = [(.15,.25)]
    if strict_fixed:
        raw = raw_vlm(source)
        anchor = read_json(CP14/"calibration-val.json")
        target = {Path(n).stem:r for n,r in zip(anchor["names"],anchor["cp9"],strict=True)}
        blind = {scenes[n] for n in subsets["all_double_blind"]}
        vlm = {}
        for f in range(5):
            fit = sorted(n for n in folds if folds[n]!=f and scenes[n] not in blind)
            hold = [n for n in ids if folds[n]==f]
            vlm.update(aligned(raw,hold,*frozen(raw,target,fit)))
    def make(v, group, point):
        leg, clipping = scaled({n:v[n] for n in group},point)
        return merge(leg,tm,cp,group)[0], clipping
    base = merge(calibrated("39",ids),tm,cp,ids)[0]
    refs = {"40":base, "41":rerank_area(base,.05)}
    if split=="400":
        refs["36"] = merge(calibrated("36",ids),None,cp,ids,pure36=True)[0]
    def draws(p):
        return np.asarray(bootstrap(p,gt,scenes,return_draws=True))
    ref_draws = {k:draws(p) for k,p in refs.items()} if split!="77" else {}
    def stats(p):
        d = draws(p) if ref_draws else []
        return dict(metrics=dashboard(p,gt,sizes["Train2000"]),
                    ci={k:np.percentile(d-v,[2.5,97.5]).tolist() for k,v in ref_draws.items()})
    output = dict(fixed={}, references={k:dashboard(p,gt,sizes["Train2000"]) for k,p in refs.items()})
    suffix = ("-strict" if strict_fixed else "") + ("-2way" if two_way else "")
    path = OUT/f"{split}-{source}{suffix}.json"
    for pt in grid:
        if pt[0]==0 and output["fixed"]:
            output["fixed"][key(pt)] = next(iter(output["fixed"].values()))
            continue
        pred, clipping = make(vlm,ids,pt)
        output["fixed"][key(pt)] = dict(**stats(pred), clipping=clipping)
        save(path,output)
    if split!="400" or strict_fixed:
        return
    raw = raw_vlm(source)
    anchor = read_json(CP14/"calibration-val.json")
    target = {Path(n).stem:r for n,r in zip(anchor["names"],anchor["cp9"],strict=True)}
    blind = {scenes[n] for n in subsets["all_double_blind"]}
    @lru_cache(None)
    def fold_predictions(outer, inner):
        fit = [n for n in ids if folds[n] not in (outer,inner) and scenes[n] not in blind]
        hold = [n for n in ids if folds[n]==inner]
        return aligned(raw,hold,*frozen(raw,target,fit)), hold
    tracks = {"B":B}
    if source=="39":
        tracks["A"]=A
    oof = {t:{} for t in tracks}
    output["choices"] = {t:[] for t in tracks}
    output["inner"] = []
    for outer in range(5):
        scores = {}
        for pt in grid:
            if pt[0]==0 and scores:
                scores[key(pt)] = next(iter(scores.values()))
                continue
            values=[]
            for inner in range(5):
                if inner==outer:
                    continue
                v, group=fold_predictions(outer,inner)
                p,_=make(v,group,pt)
                values.append(map_on(p,gt,group)["map50_95"])
            scores[key(pt)]=float(np.mean(values))
        output["inner"].append(scores)
        for track, points in tracks.items():
            pt=max(points,key=lambda x:scores[key(x)])
            v, group=fold_predictions(outer,outer)
            oof[track].update(make(v,group,pt)[0])
            output["choices"][track].append(key(pt))
    output["nested"]={t:stats(p) for t,p in oof.items()}
    save(path,output)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("split",choices=["400","77","29"])
    parser.add_argument("source",choices=["39","36"])
    parser.add_argument("--strict-fixed",action="store_true")
    parser.add_argument("--two-way",action="store_true")
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    validation(args.split,args.source,args.strict_fixed,args.two_way)
