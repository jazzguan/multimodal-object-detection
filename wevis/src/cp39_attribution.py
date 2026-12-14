"""Counterfactual changes from #47 to CP37, evaluated on train-only holdouts."""
from collections import defaultdict
import numpy as np
from cp36_eval import controls, context, variations, mix, BUILD, read_predictions, dump
from cp36_mix import associate
from cp30_fusion import iou
from pool_metrics import map_on

H2=BUILD/'cp30-h2l-w1152-tri-f0-v3'


def mat(rows):return np.array(rows,float).reshape(-1,6)


def breakdown(raw,pred,leg,gt):
    kinds='old coords rank extras confirmed protected no_new complete'.split()
    out={k:{} for k in kinds};records=defaultdict(list)
    for n,p in raw.items():
        x,y,v=map(mat,[p,pred[n],leg[n]])
        coords=x.copy();rank=x.copy();protected=x.copy();both=x.copy()
        used=set()
        links=iou(x,v)*(x[:,None,0]==v[None,:,0]);vm=((links>=.6)*v[None,:,5]).max(1,initial=0)
        g=gt[n]
        def qual(x):return (iou(x,g)*(x[:,None,0]==g[None,:,0])).max(1,initial=0)
        prior=qual(x);after=qual(y)
        for j,k,q in associate(y,x):
            used.add(j);coords[k,1:5]=y[j,1:5];both[k]=y[j];rank[k,5]=y[j,5]
            if vm[k]<.45:protected[k,1:5]=y[j,1:5]
            b='vlm_strong' if vm[k]>=.45 else 'vlm_weak' if vm[k] else 'no_vlm'
            if prior[k]>=.5 or after[j]>=.5:
                records[b].append((prior[k],after[j]))
        extra=y[[j for j in range(len(y)) if j not in used]]
        other=extra[(iou(extra,x)*(extra[:,None,0]==x[None,:,0])).max(1,initial=0)<.35]
        confirmed=other[(iou(other,v)*(other[:,None,0]==v[None,:,0])).max(1,initial=0)>.45]
        for key,array in zip(kinds,[x,coords,rank,np.vstack([x,extra]),np.vstack([x,confirmed]),protected,both,y],strict=True):
            out[key][n]=sorted(array.tolist(),key=lambda r:-r[5])[:100]
    evidence={}
    for k,vals in records.items():
        a=np.asarray(vals);evidence[k]=dict(n=len(a),mean=a.mean(0).tolist(),tp75=(a>=.75).sum(0).tolist(),tp90=(a>=.9).sum(0).tolist())
    return out,evidence


def summary(p,gt):
    res=map_on(p,gt,sorted(p));by=res['per_class']
    res['common']=float(np.mean([v['ap'] for i,v in by.items() if i not in (1,7,10,11)]))
    res['weighted']=float(np.average([v['ap'] for v in by.values()],weights=[v['gt'] for v in by.values()]))
    res['rows']=sum(map(len,p.values()))
    return res


def main():
    ctx=context();h=read_predictions(H2/'cp37-e10-tiles.json');doc={}
    for tag,data in controls(ctx).items():
        new,patch=variations(data,h,dict(weight=.85,threshold=.7,power=1.45,cut=.07,cpw=.5),ctx)
        p=mix(new,patch,move=.65,rank=0.)
        cases,ev=breakdown(data[4],p,data[0],ctx[0]);print(tag,ev,flush=True)
        doc[tag]={'match':ev,'summary':{}}
        for label,case in cases.items():
            m=summary(case,ctx[0]);doc[tag]['summary'][label]=m
            print(tag,label,m['rows'],*[round(m[k],6) for k in ['map50_95','map50','map75','weighted','common']],flush=True)
        if tag=='two400':
            for c in range(12):print(c,*[round(m['per_class'][c]['ap'],4) for m in doc[tag]['summary'].values()])
        dump(BUILD/'cp39/attribution.json',doc)

if __name__=='__main__':main()
