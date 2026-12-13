"""Select coverage, view layout, weights and redundancy pruning inside each outer fold."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
import numpy as np
from cp16a_search import FastScores, STUDY, OPT
from register_cp16a import CP14, REG, DATA, GROUPS, VIEWS, PREFIX
from import_module import read_json, manifests, stats
from eval_module_pool import load_registry, Evaluation, greedy, atomic_json, audit, gate, contribution
from fuse_teammate import read_gt
from pool_metrics import dashboard, map_on
from pool_fusion import Fusion
from pool_metrics import bootstrap

MODES=("A0_flat","A1_flat","A0_merged","A1_merged")
def model_inputs():
    groups,sizes=manifests(DATA,GROUPS,Path("split-groups.json"))
    meta,val,test,_=load_registry(REG,groups,sizes)
    history=read_json(CP14/"val-400.json")
    folds={Path(n).stem:f for n,f in history["fold_by_name"].items()}
    names=sorted(folds)
    gt={n:read_gt(DATA/"Train2000/labels"/(n+".txt")).astype(np.float32).astype(float) for n in names}
    scenes={n:groups[n]["scene_group"] for n in names}
    return meta,val,test,sizes,history,folds,names,gt,scenes

def mode_choices(mode):
    meta,val,test,sizes,hist,folds,names,gt,scenes=model_inputs()
    native,layout=mode.split("_")
    extra=[PREFIX] if layout=="merged" else [PREFIX+"_"+v for v in VIEWS]
    keys=sorted(hist["keys"]+extra)
    for k in keys:
        if k.endswith("_cp11_tiles"): meta[k]["skip_lowres"]=native=="A0"
    fast=FastScores(keys,val,meta,names,sizes["Train2000"],gt,folds)
    engine=Evaluation(meta,val,sizes["Train2000"],gt,scenes,OPT)
    engine.folds=tuple(tuple(n for n in names if folds[n]==f) for f in range(5))
    for config in ({extra[0]:1.},{k:1. for k in keys}):
        exact=[map_on(engine.predict(config,(),fold),gt,fold)["map50_95"] for fold in engine.folds]
        np.testing.assert_allclose(fast.get(tuple(sorted(config.items()))),exact,atol=1e-10,rtol=0)
    @lru_cache(None)
    def fit(pool,hold):
        inner=[i for i in range(5) if i!=hold]
        def mean(config):
            scores=fast.get(tuple(sorted(config.items())))
            return sum(scores[i] for i in inner)/len(inner)
        config=greedy(pool,meta,mean)
        # Only training-side fold scores participate in pruning.
        if len(config)>1:
            reduced=[(mean({k:w for k,w in config.items() if k!=drop}),drop) for drop in config]
            best,drop=max(reduced)
            if best>=mean(config):
                return fit(tuple(k for k in pool if k!=drop),hold)
        return dict(config=config,inner=mean(config))
    out={}
    for omitted in ["none",*keys,"cp16a_family"]:
        pool=tuple(k for k in keys if k!=omitted and not (omitted=="cp16a_family" and k.startswith(PREFIX)))
        out[omitted]=[fit(pool,f) for f in range(6)]
        atomic_json(STUDY/(mode+"-fits.json"),out)
    return mode

def main():
    with ProcessPoolExecutor(max_workers=4) as workers:
        list(workers.map(mode_choices,MODES))
    aggregate()

def aggregate(include_anchor=False, anchor_only=False, crossfit_prune=False, fixed_mode=None, pooled=False, full_ci=False):
    meta,val,test,sizes,hist,folds,names,gt,scenes=model_inputs()
    fits={} if anchor_only else {mode:read_json(STUDY/(mode+"-fits.json")) for mode in MODES}
    if include_anchor:
        fits.update({mode+"_anchor":read_json(STUDY/(mode+("-pooled-fits.json" if pooled else ("-pruned-fits.json" if crossfit_prune else "-anchor-fits.json")))) for mode in MODES})
    if fixed_mode:
        fits={k:v for k,v in fits.items() if k==fixed_mode or k==fixed_mode+"_anchor"}
    def picked(omit,fold):
        choices={m:fits[m].get(omit,fits[m]["none"])[fold] for m in fits}
        mode=max(fits,key=lambda m:choices[m]["inner"])
        return {**choices[mode],"mode":mode}
    def predict(choice,names,boxes,size):
        if choice.get("historical"):
            from cp16a_increment import anchored_predict
            return anchored_predict(choice,names,boxes,size)
        mm=deepcopy(meta)
        for k in hist["keys"]:
            if k.endswith("_cp11_tiles"): mm[k]["skip_lowres"]=choice["mode"].startswith("A0")
        fusion=Fusion(mm,boxes,size,OPT,val,(),None)
        return {n:fusion.image(n,choice["config"]) for n in names}
    def oof(omit):
        out={}
        choices=[picked(omit,f) for f in range(5)]
        for f,choice in enumerate(choices):
            out.update(predict(choice,[n for n in names if folds[n]==f],val,sizes["Train2000"]))
        return out,choices
    selected=picked("none",5)
    pred,choices=oof("none")
    final=predict(selected,sorted(test["cp14a"]),test,sizes["Test1000"])
    baseline=dashboard(val["cp14a"],gt,sizes["Train2000"])
    metrics=dashboard(pred,gt,sizes["Train2000"])
    assert abs(baseline["map50_95"]-.49846785)<1e-6
    loo={}
    for k in [*selected["config"],"cp16a_family"]:
        reduced,_=oof(k)
        loo[k]=contribution(metrics["map50_95"],map_on(reduced,gt,names)["map50_95"])
    drift=audit(stats(final,sizes["Test1000"]),stats(test["cp14a"],sizes["Test1000"]))
    decision=gate(metrics,baseline,loo,drift)
    targets=dict(common9=metrics["common9"]>=baseline["common9"]+.007,light=metrics["light_ap"]>=.50,
                 small=metrics["small_ap75"]>=.195,cp16a=loo["cp16a_family"]["delta"]>0 and
                 any(k.startswith(PREFIX) for k in selected["config"]),map=metrics["map50_95"]>=.508)
    ci=paired=family_ci=None
    if full_ci or not fixed_mode or decision["submit"]:
        bs=lambda p:np.array(bootstrap(p,gt,scenes,return_draws=True))
        draws=bs(pred)
        percentile=lambda x:np.percentile(x,[2.5,97.5]).tolist()
        paired=percentile(draws-bs(val["cp14a"]))
        family_ci=percentile(draws-bs(oof("cp16a_family")[0]))
        ci=percentile(draws)
    report=dict(selected=selected,folds=choices,baseline=baseline,nested=metrics,loo=loo,audit=drift,
                ci95=ci,paired_cp14a_ci95=paired,paired_cp16a_ci95=family_ci,gate=decision,
                targets=targets,qualifies=decision["submit"] and all(targets.values()))
    label="anchor" if anchor_only else ("joint" if include_anchor else "nested")
    if crossfit_prune: label="pruned"
    if pooled: label="pooled"
    if fixed_mode: label+="-"+fixed_mode
    atomic_json(REG/("cp16a-"+label+".json"),report)
    atomic_json(STUDY/(label+"-oof.json"),pred)
    atomic_json(STUDY/(label+"-test.json"),final)
    print(selected,metrics["map50_95"],decision,targets)
if __name__=="__main__":
    main()
