"""Paired scene bootstrap and Fold 0 diagnostics, using only saved predictions."""
import numpy as np
from metrics import _match, _average_precision
from fuse_teammate import load_zip_predictions
from cp14_cache import history, BASE, EXTRA, TILES, RUN, atoms, baseline, combine, layout, save


def small75(pred,gt,pixels):
    small=gt[:,3]*gt[:,4]*pixels<1024
    used=np.zeros(len(gt),bool)
    keep=pred[:,3]*pred[:,4]*pixels<1024
    hits=np.zeros(len(pred),bool)
    for i,p in enumerate(pred):
        inter=(np.minimum(p[1:3]+p[3:5]/2,gt[:,1:3]+gt[:,3:5]/2)-np.maximum(p[1:3]-p[3:5]/2,gt[:,1:3]-gt[:,3:5]/2)).clip(0).prod(axis=1)
        iou=inter/(gt[:,3]*gt[:,4]+p[3]*p[4]-inter)
        ok=(iou>=.75)&~used
        ids=np.flatnonzero(ok&small)
        if not len(ids):
            ids=np.flatnonzero(ok)
        if len(ids):
            j=ids[iou[ids].argmax()]
            used[j]=True
            hits[i]=keep[i]=small[j]
    return small.sum(),hits,keep


class Metric:
    def __init__(self,boxes,targets,sizes,small=True):
        self.counts=np.zeros((12,len(boxes),2),int)
        parts=[[] for _ in range(12)]
        for i,(rr,g,(w,h)) in enumerate(zip(boxes,targets,sizes,strict=True)):
            p=np.array(sorted(rr,key=lambda r:-r[5])[:100]).reshape(-1,6)
            for c in np.union1d(p[:,0],g[:,0]).astype(int):
                d=p[p[:,0]==c]
                gt=g[g[:,0]==c]
                count,hits,keep=small75(d,gt,w*h) if small else (0,np.zeros(len(d),bool),np.zeros(len(d),bool))
                self.counts[c,i]=len(gt),count
                if len(d):
                    parts[c].append((d[:,5],np.full(len(d),i),_match(d,gt),hits,keep))
        self.parts=[]
        for group in parts:
            if not group:
                self.parts.append(None)
                continue
            scores,ids,hit,shit,keep=map(np.concatenate,zip(*group))
            order=np.argsort(-scores,kind="stable")
            self.parts.append((ids[order],hit[order],shit[order],keep[order]))

    def score(self,idx):
        weights=np.bincount(idx,minlength=self.counts.shape[1])
        counts=(self.counts*weights[None,:,None]).sum(axis=1)
        maps=np.zeros(12)
        small=np.zeros(12)
        for c,p in enumerate(self.parts):
            if p is None or not counts[c,0]:
                continue
            ids,hits,shit,keep=p
            rep=weights[ids]
            matches=np.repeat(hits,rep,axis=0)
            if len(matches):
                maps[c]=_average_precision(matches,counts[c,0]).mean()
            if counts[c,1]:
                tp=np.repeat(shit[keep],rep[keep]).cumsum()
                if len(tp):
                    prec=np.maximum.accumulate((tp/np.arange(1,len(tp)+1))[::-1])[::-1]
                    pos=(tp/counts[c,1]).searchsorted(np.arange(101)/100)
                    small[c]=prec[pos[pos<len(tp)]].sum()/101
        active=counts[:,0]>0
        common=active.copy()
        common[[1,7,11]]=False
        return dict(macro=float(maps[active].mean()),common=float(maps[common].mean()),gt_weighted=float(np.average(maps,weights=counts[:,0])),light=float(maps[8]),small75=float(small[counts[:,1]>0].mean()) if counts[:,1].any() else 0.)


def main():
    names,sizes,gt,groups=layout("val")
    ids=np.arange(len(names))
    pred={k:baseline(k,names) for k in ("cp11a","cp11b","cp15a")}
    met={k:Metric(v,gt,sizes) for k,v in pred.items()}
    base={k:m.score(ids) for k,m in met.items()}
    report=dict(baselines=base,D2={})
    for k,boxes in pred.items():
        scores=[r[5] for rr in boxes for r in rr]
        cuts={}
        for cut in [0,.005,.008,.012]:
            filtered=[[r for r in rr if r[5]>=cut] for rr in boxes]
            cuts[str(cut)]=dict(count=sum(map(len,filtered)),macro=Metric(filtered,gt,sizes,False).score(ids)["macro"])
        report["D2"][k]=dict(quantiles=np.quantile(scores,[0,.1,.25,.5,.75,.9,.99,1]).tolist(),cuts=cuts)
    for k in pred:
        rr=load_zip_predictions(history(k)/"results.zip")
        test_scores=[r[5] for boxes in rr.values() for r in boxes]
        report["D2"][k]["test_audit_only"]=dict(count=len(test_scores),quantiles=np.quantile(test_scores,[0,.1,.25,.5,.75,.9,.99,1]).tolist())
    members=[ids[np.asarray(groups)==g] for g in sorted(set(groups))]
    rng=np.random.default_rng(14)
    boot=[]
    for _ in range(1000):
        idx=np.concatenate([members[i] for i in rng.integers(len(members),size=len(members))])
        a,b=[met[k].score(idx) for k in ("cp15a","cp11b")]
        boot.append({k:a[k]-b[k] for k in a})
    report["D3"]={k:dict(delta=base["cp15a"][k]-base["cp11b"][k],ci95=np.quantile([v[k] for v in boot],[.025,.975]).tolist()) for k in base["cp15a"]}
    a=atoms("val",names,sizes)
    weights={k:(.5 if "pseudocolor" in k else 1.) for k in BASE+EXTRA[2:]+[TILES[0]]+TILES[2:]}
    report["D1"]={}
    report["D4"]={}
    for key,hard,penalty,skip in [("pixel",True,True,False),("pixel_aligned",True,False,False),("normalized_penalty",False,True,False),("normalized",False,False,False),("skip",False,False,True)]:
        v=Metric(combine(a,sizes,weights,hard=hard,penalize=penalty,skip=skip,protect=False),gt,sizes)
        report["D1"][key]=v.score(ids)
        report["D4"][key]={str(size):dict(images=sizes.count(size),**v.score([i for i,s in enumerate(sizes) if s==size])) for size in sorted(set(sizes))}
    report["limitations"]=["CP15a serialized tile records already exclude boxes above 96虏 source pixels and interior-edge fragments at 0.001. Normalized gates apply to surviving candidates.", "scene_group comes from cp6-folds/groups.json; top-level split-groups.json only records filename_group.", "Paired bootstrap uses original image order to break tied scores and class means over supported GT."]
    save(RUN/"cp14-diag/report.json",report)


if __name__=="__main__":
    main()
