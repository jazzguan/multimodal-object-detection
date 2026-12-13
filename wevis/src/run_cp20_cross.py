"""CPU-only nested scene-fold selection for frozen VLM and CP17a predictions."""
import ctypes
import os
import sys
import itertools
import subprocess
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
import numpy as np

from import_module import read_json, save, manifests
from fuse_teammate import read_gt
from pool_metrics import dashboard, bootstrap, map_on

OUT = Path("runs/cp17a-cross")
REG = Path("module_registry")
DATA = Path(os.environ.get("WEVIS_DATA", "../../data"))
STUDY = Path("runs/cp16a-study")
CP14 = Path("runs/cp14a")
KEYS = ("vlm_cp16a_a1flat", "det_cp17a_f0", "teammate")
Q = np.array([.10,.25,.50,.75,.90,.99])
GRID = list(itertools.product((1.2,1.4,1.6,1.8,2.0,2.2), (.65,.70),
            ((1.2,1.),(1.5,1.),(1.8,1.),(2.0,1.),(2.2,1.)), (1.,), (1.,1.12), (.04,)))

@lru_cache(None)
def library():
    root = Path(__file__).resolve().parent
    build = root / "runs" / "cp17a-cross"
    build.mkdir(parents=True, exist_ok=True)
    path = build / ("cross.dll" if os.name == "nt" else "cross.so")
    sources = [root / f for f in ("cp20_cross_cpu.cpp", "pool_score_cpu.cpp")]
    if not path.exists() or path.stat().st_mtime < max(f.stat().st_mtime for f in sources):
        flags = ["-static"] if os.name == "nt" else ["-fPIC"]
        link = "-dynamiclib" if sys.platform == "darwin" else "-shared"
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        subprocess.run([os.environ.get("CXX", "g++"), "-O3", "-std=c++17", link,
                        *flags, "-o", tmp, sources[0]], check=True)
        tmp.replace(path)
    lib=ctypes.CDLL(str(path.resolve()))
    integer,real=ctypes.c_int,ctypes.c_double
    floats=np.ctypeslib.ndpointer(dtype=np.float64,flags="C_CONTIGUOUS")
    ints=np.ctypeslib.ndpointer(dtype=np.int32,flags="C_CONTIGUOUS")
    lib.fuse.argtypes=[integer,integer,floats,ints,floats,floats,floats,real,real,floats,ints]
    lib.fuse_masked.argtypes=[*lib.fuse.argtypes,ctypes.POINTER(real)]
    lib.fuse_trace.argtypes=[*lib.fuse_masked.argtypes, np.ctypeslib.ndpointer(dtype=np.uint32,flags="C_CONTIGUOUS")]
    lib.fuse_trace.restype=lib.fuse_masked.restype=None
    lib.score.argtypes=[integer,integer,floats,ints,floats,ints,ints,ints,ints,floats,ints,floats,integer,real,integer]
    lib.score.restype=lib.fuse.restype=None
    return lib

def pack(sources,names):
    parts=[src[n] for n in names for src in sources]
    return np.asarray([row for part in parts for row in part],dtype=float).reshape(-1,6),np.int32(np.cumsum([0]+list(map(len,parts))))

def fuse(inputs,names,weights,coords,cut,iou,boost,mask_mult=None,return_masks=False):
    rows,offsets=inputs
    result=np.empty((100*len(names),6))
    ends=np.empty(len(names)+1,dtype=np.int32)
    args=(len(names),len(weights),rows,offsets,np.array(weights,float),np.array(coords,float),
                   np.array(cut,float),iou,boost,result,ends)
    if mask_mult is None and not return_masks:
        library().fuse(*args)
    else:
        mask=np.ones(1 << len(weights)) if mask_mult is None else np.ascontiguousarray(mask_mult,dtype=float)
        if mask.shape != (1 << len(weights),) or not np.isfinite(mask).all() or (mask < 0).any():
            raise ValueError("Expected one finite nonnegative multiplier per source mask")
        pointer=mask.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        if return_masks:
            masks=np.empty(len(result),dtype=np.uint32)
            library().fuse_trace(*args,pointer,masks)
            return result[:ends[-1]],ends,masks[:ends[-1]]
        library().fuse_masked(*args,pointer)
    return result[:ends[-1]],ends

def unpack(batch,names):
    rows,ends=batch
    return {n:rows[a:b].tolist() for n,a,b in zip(names,ends,ends[1:])}

def knots(source,ids):
    return np.quantile([r[5] for n in ids for r in source[n]],Q)

def aligned(source,ids,x,y):
    if np.any(np.diff(x)<=0): raise ValueError(x)
    xp,yp=np.asarray(x),np.asarray(y)
    if xp[0]>0: xp,yp=np.r_[0,xp],np.r_[0,yp]
    if xp[-1]<1: xp,yp=np.r_[xp,1],np.r_[yp,1]
    return {n:[[*r[:5],s] for r,s in zip(source[n],np.interp([r[5] for r in source[n]],xp,yp))] for n in ids}

def inputs(src,ids,cal,fit,training):
    v,d=src[:2]
    if cal=="quantile":
        v=aligned(v,ids,knots(training[0],fit),knots(training[1],fit))
    elif cal!=1.:
        d={n:[[*r[:5],r[5]**cal] for r in d[n]] for n in ids}
    return pack((v,d),ids)

def two(data,ids,c):
    cal,iou,weights,mult,boost,cut=c
    return fuse(data,ids,weights,(1,mult),(0,cut if cal=="quantile" else cut**cal),iou,boost)

def context():
    groups,sizes=manifests(DATA,Path("../splits/groups.json"),Path("split-groups.json"))
    folds={Path(n).stem:f for n,f in read_json(CP14/"val-400.json")["fold_by_name"].items()}
    scenes={n:groups[n]["scene_group"] for n in folds}
    assert len(folds)==400 and len(set(scenes.values()))==310
    assert all(len({folds[n] for n in folds if scenes[n]==s})==1 for s in set(scenes.values()))
    gt={n:read_gt(DATA/"Train2000/labels"/(n+".txt")).astype(np.float32).astype(float) for n in folds}
    return folds,scenes,sizes,gt

def load(split):
    return [read_json(REG/k/(split+".json")) for k in KEYS]

def search():
    folds,scenes,sizes,gt=context()
    src=load("fold0_val")
    names=sorted(folds)
    groups=[[n for n in names if folds[n]==j] for j in range(5)]
    # Each inner validation fold gets a map fitted without that fold and the outer holdout.
    # Power maps are fixed and can share scores between outer splits.
    @lru_cache(None)
    def scores(outer,inner,cal):
        ids=groups[inner]
        fit=[n for n in names if folds[n] not in (outer,inner)]
        data=inputs(src,ids,cal,fit,src)
        counts=np.int32(np.cumsum([0]+[len(gt[n]) for n in ids]))
        targets=np.array([[*r,0] for n in ids for r in gt[n]])
        zeros=np.zeros(len(ids),np.int32)
        candidates=[c for c in GRID if c[0]==cal]
        def assess(c):
            rows,ends=two(data,ids,c)
            out=np.zeros(5)
            # Single-source identity path through the existing 101-point CPU scorer.
            library().score(len(ids),1,rows,ends,np.ones(1),zeros,zeros,zeros,zeros,targets,counts,out,0,0.,0)
            return out[0]
        with ThreadPoolExecutor(max_workers=6) as workers:
            values=list(workers.map(assess,candidates))
        exact=map_on(unpack(two(data,ids,candidates[0]),ids),gt,ids)["map50_95"]
        np.testing.assert_allclose(values[0],exact,atol=1e-10,rtol=0)
        return dict(zip(candidates,values))

    oof={}; choices=[]; fold_metrics=[]; grid_scores=[]
    for hold in [0,1,2,3,4,5]:
        inner=[i for i in range(5) if i!=hold]
        results=[{c:v for cal in (1.2,1.4,1.6,1.8,2.0,2.2)
                  for c,v in scores(5,i,cal).items()} for i in inner]
        averages=[float(np.mean([res[c] for res in results])) for c in GRID]
        grid_scores.append(averages)
        chosen=GRID[int(np.argmax(averages))]
        choices.append(chosen)
        if hold<5:
            ids=groups[hold]
            data=inputs(src,ids,chosen[0],[n for n in names if folds[n]!=hold],src)
            pred=unpack(two(data,ids,chosen),ids)
            oof.update(pred)
            fold_metrics.append(dashboard(pred,gt,sizes["Train2000"]))
        print("fold",hold,chosen,flush=True)
    save(OUT/"2way-oof.json",oof)
    save(OUT/"search.json",dict(configurations=GRID,inner_means=grid_scores,choices=choices,outer_metrics=fold_metrics))
    metrics={}; draws={}
    for tag,pred in zip(("VLM","CP17a","2way"),[*src[:2],oof]):
        metrics[tag]=dashboard(pred,gt,sizes["Train2000"])
        draws[tag]=np.array(bootstrap(pred,gt,scenes,return_draws=True))
        metrics[tag]["scene_ci95"]=np.percentile(draws[tag],[2.5,97.5]).tolist()
    loo={k:dict(delta=metrics["2way"]["map50_95"]-metrics[k]["map50_95"],
                paired_ci95=np.percentile(draws["2way"]-draws[k],[2.5,97.5]).tolist()) for k in ("VLM","CP17a")}
    save(OUT/"ablation-400.json",dict(images=400,scenes=310,repetitions=1000,metrics=metrics,loo_by_remaining_leg=loo,choices=choices,folds=fold_metrics))

if __name__=="__main__":
    search()
