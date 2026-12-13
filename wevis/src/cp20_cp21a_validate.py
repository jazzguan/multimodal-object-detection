"""Evaluate frozen CP9 control and CP21a, including the independent detector sweep."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np

from cp20_cp21a import (BASE, CP14, OUT, REF, REG, STAGE, aligned, context, cp_input,
                        dashboard, frozen, fuse, pack, power_filter, read_json,
                        rerank_area, save, unpack)
from pool_metrics import bootstrap
from cp20_cp21a import Pool, checked, GRID, choose
from pathlib import Path

DET = {"s":(1.4,.05,.5), "t65":(1.2,.03,.65), "t80":(1.2,.03,.8)}


def cross(vlm,tm,cp,ids,det, *, fuse_fn=None):
    dp,cut,w = det
    sources = [vlm]
    weights = [1.5]
    if tm is not None:
        sources.append(power_filter(tm,ids,1.,.013))
        weights.append(1.)
    sources.append(power_filter(cp,ids,dp,cut))
    weights.append(w)
    rows,ends,masks = (fuse_fn or fuse)(pack(sources,ids),ids,weights,[1]*len(weights),[0]*len(weights),
                           .7,1.,return_masks=True)
    return unpack((rows,ends),ids), {n:masks[a:b].tolist() for n,a,b in zip(ids,ends,ends[1:])}


def evaluate(p,gt,sizes,scenes):
    m = dashboard(p,gt,sizes)
    draws = np.array(bootstrap(p,gt,scenes,return_draws=True))

    extra = {}
    for c in ([7] if len(p)==77 else [11] if len(p)==400 else []):
        sub = {n:[r for r in rows if r[0]!=c] for n,rows in p.items()}
        targets = {n:rows[rows[:,0]!=c] for n,rows in gt.items()}
        extra[c] = np.array(bootstrap(sub,targets,scenes,return_draws=True))
    return m,draws,extra


def paired(a,b):
    return np.percentile(a-b,[2.5,97.5]).tolist()


def main():
    folds, scenes, sizes, gt = context()
    sets = read_json(BASE/"ablation-doubleblind.json")["stems"]
    ids = sorted(folds)
    db = sorted(sets["all_double_blind"])
    fit = sorted(set(ids)-set(db))
    assert len(fit)==323
    anchor = read_json(CP14/"calibration-val.json")
    cp9 = {Path(n).stem:r for n,r in zip(anchor["names"],anchor["cp9"],strict=True)}
    old,raw = read_json(REF),read_json(OUT/"raw.json")
    knots, legs = {}, {}
    for key,p in (("41_frozen",old),("s",raw),("nested",read_json(OUT/"nested.json"))):
        x,y = frozen(p,cp9,fit)
        knots[key] = dict(source=x.tolist(),target=y.tolist())
        legs[key] = aligned(p,ids,x,y)
        # Additional 400-image diagnostic with each evaluated scene excluded from CP9.
        legs[key+"_cf"] = {}
        for f in range(5):
            names = [n for n in ids if folds[n]==f]
            xy = frozen(p,cp9,[n for n in fit if folds[n]!=f])
            legs[key+"_cf"].update(aligned(p,names,*xy))
    save(OUT/"calibration.json",dict(fit=fit,knots=knots,scenes=len({scenes[n] for n in fit}),
         shared_scenes=sorted({scenes[n] for n in fit}&{scenes[n] for n in db})))
    legs["41"] = read_json(STAGE/"vlm_v2a_split_cp9/fold0_val400.json")
    cp = cp_input(ids)
    tm = read_json(REG/"teammate/fold0_val.json")
    runs = {"vlm":{"42":rerank_area(old,.2),"r":rerank_area(raw,.2),
                   "nested":rerank_area(read_json(OUT/"nested.json"),.2)}}
    for tag,group in (("400",ids),("77",db),("29",sorted(sets["unleaked_double_blind"]))):
        variants = runs[tag] = {}
        for k in ("41","41_frozen","s","s06","t65","t80","41_frozen_cf","s_cf"):
            if tag!="400" and k.endswith("_cf"):
                continue
            p,_ = cross(legs.get(k,legs["s"]), None if tag=="400" else tm, cp, group, DET.get(k,DET["s"]))
            variants[k] = rerank_area(p,.06 if k=="s06" else .05)
    runs["400"]["nested_cf"] = rerank_area(cross(legs["nested_cf"],None,cp,ids,DET["s"])[0],.05)
    # Remove the entire 77-image scene union in the stricter diagnostic.
    clean = [n for n in fit if scenes[n] not in {scenes[i] for i in db}]
    for k,p in (("41",old),("s",raw)):
        leg = aligned(p,db,*frozen(p,cp9,clean))
        for tag in ("77","29"):
            group = sorted(runs[tag]["41"])
            runs[tag][k+"_scene"] = rerank_area(cross(leg,tm,cp,group,DET["s"])[0],.05)
    # Refit CP9 on predictions from the same outer recipe, avoiding indirect
    # use of held-out labels via the other folds' weight selections.
    pool = Pool(sizes["Train2000"],checked("val400",ids))
    choices = read_json(OUT/"selection.json")["choices"]
    strict = {"41_strict":{}, "s_strict":{}}
    for f,choice in enumerate(choices):
        group = [n for n in ids if folds[n]==f]
        train = [n for n in fit if folds[n]!=f]
        for k,point in zip(strict,(None,GRID[choice])):
            p = pool.predict(ids,f,point)[0]
            strict[k].update(aligned(p,group,*frozen(p,cp9,train)))
    for k,leg in strict.items():
        runs["400"][k] = rerank_area(cross(leg,None,cp,ids,DET["s"])[0],.05)
    # Lock new view weights on the scene-disjoint 277 only for blind evaluation.
    arms = [{n:r for f in range(5) for n,r in pool.predict(
            [i for i in ids if folds[i]==f],f,pt)[0].items()} for pt in GRID]
    checks = [dashboard(rerank_area({n:p[n] for n in clean},.2),gt,sizes["Train2000"]) for p in arms]
    idx = choose(checks)
    save(OUT/"blind.json",dict(clean=clean,index=idx,checks=checks))
    p = arms[idx]
    leg = aligned(p,db,*frozen(p,cp9,clean))
    for tag in ("77","29"):
        group = sorted(runs[tag]["41"])
        runs[tag]["s_blind"] = rerank_area(cross(leg,tm,cp,group,DET["s"])[0],.05)
    with ProcessPoolExecutor(6) as workers:
        jobs = {}
        for tag,variants in runs.items():
            jobs[tag] = {}
            for k,p in variants.items():
                if k=="41_frozen" and p==variants["41"]:
                    jobs[tag][k] = jobs[tag]["41"]
                else:
                    jobs[tag][k] = workers.submit(evaluate,p,gt,sizes["Train2000"],scenes)
        report = {}
        for tag,batch in jobs.items():
            results = {k:j.result() for k,j in batch.items()}
            report[tag] = {}
            for k,(m,d,extra) in results.items():
                ci = {b:paired(d,draws) for b,(_,draws,_) in results.items() if b!=k}
                report[tag][k] = dict(metrics=m,ci=ci,excluded_ci={
                    c:{b:paired(arr,res[2][c]) for b,res in results.items() if b!=k}
                    for c,arr in extra.items()})
                print(tag,k,m["map50_95"],ci.get("41",ci.get("42")),flush=True)
            save(OUT/"validation.json",report)


if __name__=="__main__":
    main()
