"""Cross-fit forward addition to the historical CP14a fold-specific recipe."""
from cp16a_nested import model_inputs,MODES
from functools import lru_cache
import numpy as np
from cp16a_search import FastScores, STUDY
from register_cp16a import CP14, PREFIX, VIEWS
from import_module import read_json
from eval_module_pool import atomic_json
from pool_metrics import map_on
from cp16a_replay import combine
from concurrent.futures import ProcessPoolExecutor

def anchored_predict(choice,names,boxes,sizes):
    weights=choice["config"]
    order=choice["order"]
    out={}
    for low in (True,False):
        subset=[n for n in names if (sizes[n][0]<=700)==low]
        w={k:weights[k] for k in order if k in weights and not (k.endswith("_tiles") and low and
                 (choice["mode"].startswith("A0") or not k.endswith("_cp11_tiles")))}
        rr=combine({k:[boxes[k][n] for n in subset] for k in w},[sizes[n] for n in subset],
                   w,skip=False,area=choice["area"],protect=choice["protect"])
        out.update(zip(subset,rr,strict=True))
    return out

def fits(mode, crossfit_prune=False, pooled=False):
    meta,val,test,sizes,hist,folds,names,gt,scenes=model_inputs()
    deploy=read_json(CP14/"selected.json")
    native,layout=mode.split("_")
    views=[PREFIX] if layout=="merged" else [PREFIX+"_"+v for v in VIEWS]
    keys=hist["keys"]+views
    for k in hist["keys"]:
        if k.endswith("_cp11_tiles"): meta[k]["skip_lowres"]=native=="A0"
    table={}
    for hold in range(6):
        if hold<5:
            ws,area,eps,protect=hist["outer"][hold]["config"]
            initial=dict(zip(hist["keys"],ws,strict=True))
        else:
            initial=deploy["weights"]
            area,protect=deploy["area"],deploy["protect"]
        score=FastScores(keys,val,meta,names,sizes["Train2000"],gt,folds,True,area,protect)
        inner=[j for j in range(5) if j!=hold]
        def value(w):
            scores=score.get(tuple(sorted(w.items())))
            return sum(scores[j] for j in inner)/len(inner)
        # Check the accelerated replay against the reference WBF and official AP.
        w={k:v for k,v in initial.items() if v}
        w.update({k:1/len(views) for k in views})
        def export(config):
            return dict(config=config,order=keys,area=area,protect=protect,mode=mode,
                        inner=value(config),historical=True)
        p=anchored_predict(export(w),names,val,sizes["Train2000"])
        expected=[map_on(p,gt,[n for n in names if folds[n]==f])["map50_95"] for f in range(5)]
        np.testing.assert_allclose(score.get(tuple(sorted(w.items()))),expected,atol=2e-7,rtol=0)
        @lru_cache(None)
        def ablated_config(pool):
            # Cross-fit the incremental source weight on three inner folds,
            # then score it on the fourth. The outer fold never enters this path.
            base={k:v for k,v in initial.items() if v and k in pool}
            keep=[k for k in views if k in pool]
            choices=[base]+[{**base,**{k:weight/len(views) for k in keep}} for weight in (.5,1.,1.5,2.)]
            scores=np.array([score.get(tuple(sorted(c.items()))) for c in choices])
            oof=[]
            for i in inner:
                train=[j for j in inner if j!=i]
                best=int(scores[:,train].mean(axis=1).argmax())
                oof.append(scores[best,i])
            best=int(scores[:,inner].mean(axis=1).argmax())
            return choices[best],float(np.mean(oof))
        @lru_cache(None)
        def clean(pool):
            config,quality=ablated_config(pool)
            alternatives=[tuple(m for m in pool if m!=k) for k in config if len(config)>1]
            if alternatives:
                best=max(alternatives,key=lambda ks:ablated_config(ks)[1])
                if ablated_config(best)[1]>=quality:
                    return clean(best)
            return {**export(config),"inner":quality}
        if pooled:
            # The LOO gate is pooled AP over held images. Apply backward
            # selection to the same estimand inside the training partition.
            train_membership={n:int(f==hold) for n,f in folds.items()}
            pooled_score=FastScores(keys,val,meta,names,sizes["Train2000"],gt,train_membership,True,area,protect)
            def pooled_value(config):
                return pooled_score.get(tuple(sorted(config.items())))[0]
        @lru_cache(None)
        def prune_locked(pool):
            config={k:v for k,v in initial.items() if k in pool and v}
            config.update({k:1/len(views) for k in views if k in pool})
            while len(config)>1:
                reduced=[{k:v for k,v in config.items() if k!=drop} for drop in config]
                best=max(reduced,key=pooled_value)
                if pooled_value(best)<pooled_value(config)-1e-12: break
                config=best
            return export(config)
        for omitted in ["none",*keys,"cp16a_family"]:
            if pooled:
                pool=tuple(k for k in keys if k!=omitted and not (omitted=="cp16a_family" and k in views))
                table.setdefault(omitted,[]).append(prune_locked(pool))
                continue
            if crossfit_prune:
                pool=tuple(k for k in keys if k!=omitted and not (omitted=="cp16a_family" and k in views))
                table.setdefault(omitted,[]).append(clean(pool))
                continue
            start={k:v for k,v in initial.items() if v and k!=omitted}
            eligible=[k for k in views if k!=omitted and omitted!="cp16a_family"]
            configs=[start]+[{**start,**{k:weight/len(views) for k in eligible}} for weight in (.5,1.,1.5,2.)]
            config=max(configs,key=value)
            # Backward elimination sees training folds only.
            while len(config)>1:
                reduced=[{k:v for k,v in config.items() if k!=drop} for drop in config]
                best=max(reduced,key=value)
                if value(best)<value(config)-1e-12: break
                config=best
            table.setdefault(omitted,[]).append(export(config))
        score.get.cache_clear()
        if pooled: pooled_score.get.cache_clear()
    atomic_json(STUDY/(mode+("-pooled-fits.json" if pooled else ("-pruned-fits.json" if crossfit_prune else "-anchor-fits.json"))),table)
    print(mode,flush=True)
if __name__=="__main__":
    with ProcessPoolExecutor(max_workers=4) as workers:
        import sys
        list(workers.map(fits,MODES,["--crossfit-prune" in sys.argv]*len(MODES),["--pooled" in sys.argv]*len(MODES)))
