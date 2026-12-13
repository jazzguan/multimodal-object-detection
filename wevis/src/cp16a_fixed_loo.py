"""Fixed-recipe LOO and paired scene bootstrap for the CP14a incremental replay."""
from pathlib import Path
import numpy as np
from cp16a_replay import combine, replay
from register_cp16a import CP14, REG, DATA, GROUPS, VIEWS, PREFIX
from import_module import read_json, manifests
from eval_module_pool import atomic_json
from fuse_teammate import read_gt
from pool_metrics import bootstrap, map_on
from eval_module_pool import audit,gate,contribution
from import_module import stats

def main():
    hist=read_json(CP14/"val-400.json")
    selected=read_json(CP14/"selected.json")
    groups,all_sizes=manifests(DATA,GROUPS,Path("split-groups.json"))
    sizes=all_sizes["Train2000"]
    folds={Path(n).stem:f for n,f in hist["fold_by_name"].items()}
    modes=["A0_flat","A1_flat","A0_merged","A1_merged"]
    data=Path("runs/cp16a-study")
    names=sorted(read_json(data/"A0_base.json"))
    gt={n:read_gt(DATA/"Train2000/labels"/(n+".txt")).astype(np.float32).astype(float) for n in names}
    metrics=read_json(REG/"cp16a-replay.json")
    test=replay("test",modes)[0]
    scenes={n:groups[n]["scene_group"] for n in names}
    ref=stats(read_json(REG/"cp14a/test1000.json"),all_sizes["Test1000"])
    draws={}
    for tag in ["A0_base","A1_base",*modes]:
        draws[tag]=np.asarray(bootstrap(read_json(data/(tag+".json")),gt,scenes,return_draws=True))
    out={}
    raw={k:read_json(REG/k/"fold0_val.json") for k in [*selected["weights"],PREFIX,*[PREFIX+"_"+v for v in VIEWS]]}
    for mode in modes:
        native,layout=mode.split("_")
        loo={}
        for omitted in [k for k,v in selected["weights"].items() if v]+[PREFIX]:
            pred={}
            for f,outer in enumerate(hist["outer"]):
                ws,area,eps,protect=outer["config"]
                weights=dict(zip(hist["keys"],ws,strict=True))
                if omitted!=PREFIX:
                    if layout=="flat":
                        weights.update({PREFIX+"_"+v:1/3 for v in VIEWS})
                    else:
                        weights[PREFIX]=1.
                    weights[omitted]=0.
                for low in (True,False):
                    sub=[n for n in names if folds[n]==f and (sizes[n][0]<=700)==low]
                    w=weights.copy()
                    for k in w:
                        if low and k.endswith("_tiles") and (native=="A0" or not k.endswith("_cp11_tiles")):
                            w[k]=0.
                    pred.update(zip(sub,combine({k:[raw[k][n] for n in sub] for k in w if w[k]},
                                 [sizes[n] for n in sub],w,area=area,skip=False,protect=protect),strict=True))
            loo[omitted]=contribution(metrics[mode]["map50_95"],map_on(pred,gt,names)["map50_95"])
        drift=audit(stats(test[mode],all_sizes["Test1000"]),ref)
        paired=lambda a,b:np.percentile(draws[a]-draws[b],[2.5,97.5]).tolist()
        out[mode]=dict(loo=loo,audit=drift,gate=gate(metrics[mode],metrics["A0_base"],loo,drift),
                       paired_ci_vs_cp14a=paired(mode,"A0_base"),paired_ci_cp16a=paired(mode,native+"_base"),
                       paired_ci_coverage=paired("A1_"+layout,"A0_"+layout))
        atomic_json(data/(mode+"-replay-test.json"),test[mode])
        atomic_json(REG/"cp16a-fixed-loo.json",out)
        print(mode,out[mode]["gate"],flush=True)

if __name__=="__main__":
    main()
