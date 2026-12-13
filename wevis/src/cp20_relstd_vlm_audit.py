"""Audit the exact contributing VLM atoms for the rare-class Test1000 leaders."""
from archive_checkpoint import verify_test_zip
import numpy as np
from cp16a_replay import DATA, TILES
from cp20_cp18a_3fold import quantize_and_package
from cp20_relstd import BASE, CP, OUT, SFT, STAGE, Replay, context, metrics
from cp20_relstd_cross import RARE, overlap
from run_cp20_cross import fuse, pack, read_json, save


def trace(replay,n,config,divisor):
    fn,beta,scope,_=config
    keys=CP if scope=="cp16a_only" else (*CP,*SFT)
    base,area,protect=replay.config[5]
    weights={**base,**dict.fromkeys(CP,1.)}
    active=[k for k,w in weights.items() if w and not
            (k in TILES and replay.sizes[n][0]<=700 and not k.endswith("_cp11_tiles"))]
    whole=[k for k in active if k not in TILES]
    inputs={}
    for k in active:
        if k in keys:
            inputs[k]=replay.atom(k,n,fn,beta,divisor)
        else:
            inputs[k]=replay.rows[k][n]
    fused=[]
    for small,subset in ((False,whole),(True,whole+[k for k in active if k in TILES])):
        src=[{n:[r for r in inputs[k] if (r[3]*r[4]<=area and not(protect and r[0]==8))==small]} for k in subset]
        w=[weights[k]*(2 if not small and k in CP else 1) for k in subset]
        rows,_,masks=fuse(pack(src,[n]),[n],w,[1]*len(w),[0]*len(w),.65,1,return_masks=True)
        for r,mask in zip(rows,masks,strict=True):
            c,x,y,bw,bh,s=r
            l,t=max(0,x-bw/2),max(0,y-bh/2)
            right,b=min(1,x+bw/2),min(1,y+bh/2)
            if right>l and b>t:
                fused.append(([c,(l+right)/2,(t+b)/2,right-l,b-t,s],
                              [k for j,k in enumerate(subset) if int(mask)&(1<<j)]))
    return sorted(fused,key=lambda pair:-pair[0][5])[:100]


def main():
    folds,_,sizes,gt=context()
    val=Replay("val",sizes["Train2000"])
    ablation={}
    for fn,beta in (("inv",0.),("exp",2.),("exp",4.),("inv",3.)):
        pred={n:val_atom(val,n,fn,beta) for n in folds}
        ablation[f"{fn}-{beta}"]=metrics(pred,gt,val.sizes)
    save(OUT/"cp16a-two-view.json",ablation)
    v=Replay("test",sizes["Test1000"])
    chosen=read_json(OUT/"selection.json")["choices"][-1]
    raw=read_json(OUT/"test1000.json")
    ref=read_json(STAGE/"vlm_v2a_split/test-audit.json")["stats"]
    folder=(OUT/"diagnostic-J").resolve()
    rep,rows=quantize_and_package(folder,raw,v.sizes,ref)
    verify_test_zip(folder/"results.zip",DATA/"Test1000/visible")
    tables={}
    control=read_json(STAGE/"vlm_v2a_split/test1000.json")
    for c,label in RARE.items():
        def top(p):
            return sorted(((n,i,r) for n in sorted(p) for i,r in enumerate(p[n]) if r[0]==c),
                          key=lambda a:-a[2][5])[:15]
        prior=top(control)
        entries=[]
        for n,i,r in top(rows):
            actual,sources=trace(v,n,chosen["config"],chosen["divisor"])[i]
            np.testing.assert_allclose(actual,r,rtol=0,atol=2e-6)
            incumbent=any(m==n and overlap(b,r)>=.5 for m,_,b in prior)
            entries.append(dict(stem=n,xywh=r[1:5],score=r[5],sources=sources,
                                new_single_source=len(sources)==1 and not incumbent))
        tables[label]=entries
    save(OUT/"vlm-test.json",dict(rare=tables,abnormal=sum(r["new_single_source"] for t in tables.values() for r in t),
        audit=rep,validation=read_json(OUT/"validation.json")))


def val_atom(val,n,fn,beta):
    from cp16a_replay import fuse_atoms
    return fuse_atoms([val.atom(k,n,fn,beta) for k in CP],[1,1],.65)


if __name__=="__main__":
    main()
