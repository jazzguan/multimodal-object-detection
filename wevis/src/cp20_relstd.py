"""CPU-only replay and nested scene CV for the locked A1_split VLM."""
import itertools
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from cp16a_replay import CP14, PREFIX, REG, TILES, fuse_atoms, split_combine
from cp20_stage0_vlm import ROOT as STAGE
from pool_metrics import bootstrap, dashboard
from run_cp20_cross import context, library, pack, read_json, save

OUT = Path("runs/cp20-relstd")
SFT = ("sft_gray", "sft_pseudocolor", "sft_wevis4")
CP = tuple(PREFIX+"_"+v for v in ("highres", "mirror"))
BASE = ("inv", 0., "cp16a_only", "raw")
GRID = [BASE, *itertools.product(("inv", "exp"), (1., 1.5, 2., 3., 4.),
                                 ("cp16a_only", "cp16a_plus_sft"), ("raw", "val_median_norm"))]


def factor(r, fn, beta):
    return math.exp(-beta*r) if fn == "exp" else 1/(1+beta*r)


class Replay:
    def __init__(self, split, sizes):
        self.split = split
        cache = "fold0_val" if split == "val" else "test1000"
        history = read_json(CP14/"val-400.json")
        selected = read_json(CP14/"selected.json")
        self.config = [(dict(zip(history["keys"], w, strict=True)), area, protect)
                       for w,area,eps,protect in (o["config"] for o in history["outer"])]
        self.config.append((selected["weights"], selected["area"], selected["protect"]))
        self.sizes = sizes
        self.rows = {k:read_json(REG/k/(cache+".json")) for k in [*selected["weights"], *CP]}
        self.raw = {}
        self.audit = {}
        for key in (*CP, *SFT):
            names = ["cp16a_"+key.split("_")[-1]] if key in CP else [key+"_"+v for v in ("normal","mirror","scale")]
            self.raw[key] = [read_json(OUT/"raw_atoms"/(n+"-"+split+".json")) for n in names]
            if any(v.keys()!=self.rows[key].keys() for v in self.raw[key]):
                raise ValueError((key, split, "stems"))
            errors = []
            for n, ref in self.rows[key].items():
                actual = self.atom(key, n, "inv", 0.)
                if len(actual)!=len(ref):
                    raise ValueError((key, n, "count"))
                errors.extend(abs(x-y) for a,b in zip(actual,ref) for x,y in zip(a,b,strict=True))
            self.audit[key] = max(errors, default=0.)
            if self.audit[key] >= 1e-5:
                raise ValueError((key, split, self.audit[key]))

    @lru_cache(maxsize=50000)
    def atom(self,key,n,fn,beta,divisor=1.):
        views = [[[*r[:5], r[5]*factor(r[6],fn,beta)/divisor] for r in v[n]] for v in self.raw[key]]
        return views[0] if key in CP else fuse_atoms(views,[1,1,1],.55)

    def training_divisor(self, config, names):
        if self.split != "val":
            raise ValueError("Median normalization must be fitted on Train2000 validation scenes")
        fn, beta, scope, normalization = config
        if normalization == "raw":
            return 1.
        keys = CP if scope == "cp16a_only" else (*CP, *SFT)
        values = [factor(row[6], fn, beta) for key in keys for view in self.raw[key]
                  for name in names for row in view[name]]
        return float(np.median(values))

    def predict(self,names,fold,config,divisor):
        fn,beta,scope,_ = config
        keys = CP if scope=="cp16a_only" else (*CP,*SFT)
        base,area,protect = self.config[fold]
        out = {}
        for low in (True,False):
            ids = [n for n in names if (self.sizes[n][0]<=700)==low]
            w = {**base, **dict.fromkeys(CP,1.)}
            for k in TILES:
                if low and not k.endswith("_cp11_tiles"):
                    w[k]=0
            atoms = {}
            for k in w:
                if not w[k]:
                    continue
                if k in keys:
                    values = [self.atom(k,n,fn,beta,divisor) for n in ids]
                else:
                    values = [self.rows[k][n] for n in ids]
                atoms[k]=values
            out.update(zip(ids,split_combine(atoms,ids,w,area,protect),strict=True))
        return out


def metrics(pred, gt, sizes):
    m=dashboard(pred,gt,sizes)
    m["noTri"]=float(np.mean([v["ap"] for k,v in m["per_class"].items() if k!=11 and v]))
    return m


def paired(pred, ref, gt, scenes):
    draws=lambda p: np.array(bootstrap(p,gt,scenes,return_draws=True))
    return np.percentile(draws(pred)-draws(ref),[2.5,97.5]).tolist()


def quick_map(pred,gt):
    ids=sorted(pred)
    zeros=np.zeros(len(ids),np.int32)
    rows,ends=pack([pred],ids)
    targets=np.array([[*r,0.] for n in ids for r in gt[n]])
    counts=np.int32(np.cumsum([0]+[len(gt[n]) for n in ids]))
    scores=np.zeros(5)
    library().score(len(ids),1,rows,ends,np.ones(1),zeros,zeros,zeros,zeros,targets,counts,scores,0,0.,0)
    return scores[0]


def main():
    folds,scenes,sizes,gt=context()
    groups=[[n for n in sorted(folds) if folds[n]==i] for i in range(5)]
    val=Replay("val",sizes["Train2000"])
    test=Replay("test",sizes["Test1000"])
    baseline={n:r for f,g in enumerate(groups) for n,r in val.predict(g,f,BASE,1.).items()}
    expected=read_json(STAGE/"vlm_v2a_split/fold0_val400.json")
    assert expected==baseline
    ref=metrics(baseline,gt,val.sizes)
    archived=read_json(STAGE/"vlm_v2a_split/val-400.json")["metrics"]
    assert read_json_metrics(ref)==archived
    assert abs(quick_map(baseline,gt)-ref["map50_95"])<1e-10
    save(OUT/"baseline.json",dict(val=val.audit,test=test.audit,metrics=ref))
    @lru_cache(None)
    def divisor(config,excluded):
        return val.training_divisor(config, [n for n in folds if folds[n] not in excluded])
    oof={}
    choices=[]
    for outer in range(6):
        inner=[i for i in range(5) if i!=outer]
        scores=[]
        for config in GRID:
            values=[]
            for i in inner:
                excluded=tuple(sorted((outer,i)))
                # Lock the outer recipe throughout inner selection. Final deployment uses recipe 5.
                pred=val.predict(groups[i],outer,config,divisor(config,excluded))
                values.append(quick_map(pred,gt))
            scores.append(values)
        chosen=GRID[int(np.argmax(np.mean(scores,axis=1)))]
        scale=divisor(chosen,(outer,))
        choices.append(dict(config=chosen,divisor=scale,inner_folds=inner,inner_scores=scores))
        if outer<5:
            oof.update(val.predict(groups[outer],outer,chosen,scale))
        save(OUT/"selection.json",dict(grid=GRID,choices=choices))
        print("fold",outer,chosen,scale,flush=True)
    save(OUT/"fold0_val400.json",oof)
    m=metrics(oof,gt,val.sizes)
    ci=paired(oof,baseline,gt,scenes)
    gates=dict(map=m["map50_95"]-ref["map50_95"]>=.004,noTri=m["noTri"]-ref["noTri"]>=.004,
               ci=ci[0]>0,small=m["small_ap75"]>=.205,light=m["light_ap"]>=.517,low=m["360p"]>=.53)
    save(OUT/"validation.json",dict(metrics=m,paired_ci95=ci,gates=gates))
    save(OUT/"test1000.json",test.predict(sorted(sizes["Test1000"]),5,chosen,scale))


def read_json_metrics(m):
    return {k:({str(c):s for c,s in v.items()} if k=="per_class" else v) for k,v in m.items() if k!="noTri"}


if __name__=="__main__":
    main()
