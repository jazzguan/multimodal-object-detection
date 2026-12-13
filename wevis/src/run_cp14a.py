"""Five scene-grouped outer folds with discrete selection on inner validation folds."""
from functools import lru_cache
import numpy as np
from cp14_cache import (BASE, EXTRA, TILES, RUN, OLD, atoms, baseline, combine, fuse,
                        layout, load, save, sources)
from diag_cp15a import Metric
from fuse_teammate import write_and_verify_zip

ROOT=RUN/"cp14a"
KEYS=BASE+EXTRA+TILES


def cv():
    names,sizes,gt,groups=layout("val")
    ids=np.arange(len(names))
    rng=np.random.default_rng(14)
    ordered=rng.permutation(sorted(set(groups)))
    fold={g:i%5 for i,g in enumerate(ordered)}
    parts=[ids[np.asarray([fold[g] for g in groups])==i] for i in range(5)]
    atomic={eps:atoms("val",names,sizes,eps) for eps in (.001,.005)}

    def materialize(cfg):
        weights,area,eps,protect=cfg
        return combine(atomic[eps],sizes,dict(zip(KEYS,weights)),area=area,protect=protect)

    @lru_cache(None)
    def scores(cfg):
        m=Metric(materialize(cfg),gt,sizes)
        return [m.score(p) for p in parts]

    def fit(inner):
        def value(cfg):
            ms=scores(cfg)
            return np.mean([.5*ms[i]["macro"]+.3*ms[i]["common"]+.1*ms[i]["light"]+.1*ms[i]["small75"] for i in inner])
        w=tuple((.5 if "pseudocolor" in k else 1.) if k in BASE else 0. for k in KEYS)
        cfg=(w,.005,.001,True)
        def vary(cfg,k,v):
            ws=list(cfg[0])
            ws[KEYS.index(k)]=v
            return (tuple(ws),*cfg[1:])
        # Fixed-order forward selection. Each source gets one discrete weight.
        for k in ["wevis4_whole","epochs6","bidirectional","wevis2_whole",*TILES]:
            cfg=max([cfg]+[vary(cfg,k,v) for v in (.5,1.,1.5,2.)],key=value)
        for axis,variants in [(3,[True,False]),(2,[.001,.005]),(1,[.005,.003,.008])]:
            opts=[cfg]
            for v in variants:
                alt=list(cfg)
                alt[axis]=v
                opts.append(tuple(alt))
            cfg=max(opts,key=value)
        before=cfg
        loo={k:float(value(vary(cfg,k,0))-value(cfg)) for k in KEYS if cfg[0][KEYS.index(k)]}
        if loo and max(loo.values())>0:
            cfg=vary(cfg,max(loo,key=loo.get),0)
        return cfg,dict(before=before,delta_remove=loo,excluded=[k for k,w in zip(KEYS,cfg[0]) if not w])
    folds=[]
    oof=[None]*400
    for i,outer in enumerate(parts):
        cfg,loo=fit([j for j in range(5) if i!=j])
        pred=materialize(cfg)
        for j in outer:
            oof[j]=pred[j]
        folds.append(dict(images=len(outer),config=cfg,loo=loo,metrics=scores(cfg)[i]))
        print("outer",i,folds[-1]["metrics"],flush=True)
    cfg,loo=fit(range(5))
    report=Metric(oof,gt,sizes)
    low=[i for i,(w,h) in enumerate(sizes) if w<=700]
    anchor=Metric(baseline("cp11b",names),gt,sizes)
    scores_oof=report.score(ids)
    out=dict(count=400,metrics=dict(map50_95=scores_oof["macro"],**scores_oof),outer=folds,
             lowres=report.score(low),cp11b_lowres=anchor.score(low),loo=loo,keys=KEYS,
             fold_by_name={n:fold[g] for n,g in zip(names,groups)})
    # Confidence calibration uses out-of-fold validation scores with no Test1000 inputs.
    refs=sources("val")
    past=load(OLD/"runs/cp9/val-400.json")
    anchor9=[]
    for n in names:
        models=[]
        for k in past["models"]:
            rr=[load(p/(n+".json")) for p in refs["legacy_"+k]]
            views=[[[*b[:5],p*s] for b,p,s in zip(r["predictions"],r["posterior"]["presence"],r["ranking_scores"],strict=True)] for r in rr]
            models.append(fuse(views,[1]*len(views),.55))
        anchor9.append(fuse(models,past["weights"],.55))
    m9=Metric(anchor9,gt,sizes,False).score(ids)["macro"]
    if abs(m9-past["metrics"]["map50_95"])>.00001:
        raise ValueError(("cp9 validation reproduction",m9,past["metrics"]["map50_95"]))
    save(ROOT/"calibration-val.json",dict(cp9=anchor9,cp11b=baseline("cp11b",names),names=names))
    save(ROOT/"val-400.json",out)
    save(ROOT/"selected.json",dict(weights=dict(zip(KEYS,cfg[0])),area=cfg[1],eps=cfg[2],protect=cfg[3],skip=True))
    export("val",names,oof)


def export(split,names,boxes):
    for n,rr in zip(names,boxes,strict=True):
        save(ROOT/split/(n+".json"),dict(name=n,predictions=rr))
    if split=="test":
        data={n.rsplit(".",1)[0]:r for n,r in zip(names,boxes)}
        save(ROOT/"results-summary.json",write_and_verify_zip(data,sorted(data),ROOT/"results.zip"))


def audit_cv():
    names,sizes,gt,groups=layout("val")
    ids=np.arange(len(names))
    boxes=[load(ROOT/"val"/(n+".json"))["predictions"] for n in names]
    ours=Metric(boxes,gt,sizes,False)
    previous=Metric(baseline("cp11b",names),gt,sizes,False)
    members=[ids[np.asarray(groups)==g] for g in sorted(set(groups))]
    rng=np.random.default_rng(14)
    differences=[]
    for _ in range(1000):
        sample=np.concatenate([members[i] for i in rng.integers(len(members),size=len(members))])
        differences.append(ours.score(sample)["macro"]-previous.score(sample)["macro"])
    report=load(ROOT/"val-400.json")
    report["macro_delta_cp11b"]=ours.score(ids)["macro"]-previous.score(ids)["macro"]
    report["macro_delta_scene_ci95"]=np.quantile(differences,[.025,.975]).tolist()
    save(ROOT/"val-400.json",report)


def main():
    cv()
    audit_cv()
    cfg=load(ROOT/"selected.json")
    names,sizes,_,_=layout("test")
    a=atoms("test",names,sizes,cfg.pop("eps"))
    export("test",names,combine(a,sizes,**cfg))


if __name__=="__main__":
    main()
