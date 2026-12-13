"""Identify why a class changed: association count, localization or score ordering."""
import argparse,json
import numpy as np
from cp36_eval import controls,context,variations,CASES,mix,measure,delta_metrics,paired,record,BUILD,read_predictions,dump
from cp30_fusion import iou
from metrics import _match,evaluate_map


def classify(prior,after,ctx,c):
    names=sorted(prior);gt=ctx[0]
    g={n:gt[n][gt[n][:,0]==c] for n in names}
    rows=[];report={}
    for label,pred in [('before',prior),('after',after)]:
        evidence=[];w=[];det={}
        for n in names:
            a=np.array([r for r in pred[n] if r[0]==c],float).reshape(-1,6);det[n]=a
            ov=iou(a,g[n]);hits=_match(a,g[n]);best=ov.max(0,initial=0).tolist();w+=best
            for j,box in enumerate(a):evidence.append((float(box[5]),n,j,float(hits[j].mean()),float(ov[j].max(initial=0))))
            if len(g[n]):rows.append([label,n,len(g[n]),best,a[:len(g[n]),5].tolist()])
        ranked=sorted(evidence,key=lambda x:-x[0]);m=evaluate_map([det[n] for n in names],[g[n] for n in names])
        report[label]=dict(stats=m['per_class'][c],mean=float(np.mean(w)),hits=[sum(int(v>=t) for v in w) for t in (.5,.75,.9)],
                           ranked=ranked[:3*len(w)])
    report['targets']=rows
    return report


def diagnose(a):
    d=BUILD/a.name;ctx=context();src=read_predictions(d/(a.key+'.json'))
    cfg=dict(weight=a.weight,threshold=.7,power=1.45,cut=.07,cpw=.5)
    summary={}
    for tag,data in controls(ctx).items():
        raw,patch=variations(data,src,cfg,ctx);pred=mix(raw,patch,**CASES[a.method]);ref=data[5]
        doc=summary[tag]={}
        for c in a.classes:
            if not data[-1]['per_class'][c]:continue
            doc[c]=classify(ref,pred,ctx,c)
            for k in ['before','after']:
                r=doc[c][k];print(tag,c,k,r['stats']['gt'],round(r['stats']['ap'],6),round(r['mean'],6),r['hits'],flush=True)
        if a.ci:doc['paired']=paired(ref,pred,ctx);print(tag,'vs CP24',doc['paired'],flush=True)
        dump(d/f'diagnose-{a.key}-{a.method}-{a.weight}.json',summary)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('--key',required=True)
    p.add_argument('--method',default='location');p.add_argument('--weight',type=float,default=.85)
    p.add_argument('--classes',type=int,nargs='+',default=[7,1,10,11]);p.add_argument('--ci',action='store_true')
    diagnose(p.parse_args())
