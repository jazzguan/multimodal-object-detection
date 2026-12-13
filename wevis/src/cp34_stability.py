"""Paired AP and sub-threshold stability of coordinate-only experiments."""
import argparse,json
import numpy as np
from cp30_fusion import iou
from cp34_assess import context,load,BUILD,SCHEMES,read_predictions,votes,adjust,dump,measure,delta_metrics
from cp24_interval import paired


def locations(pred,ctx):
    # No image fitting: pair highest-ranked likely true positives with GT once.
    rows={}
    for n in sorted(pred):
        p=np.asarray(pred[n],float).reshape(-1,6);g=ctx[0][n]
        ov=iou(p,g)*(p[:,None,0]==g[None,:,0]);used=set()
        for j,r in enumerate(p):
            if not len(g):continue
            k=ov[j].argmax()
            if k in used or ov[j,k]<.45:continue
            used.add(k);rows[n,k]=(j,ov[j,k],int(r[0]))
    return rows


def diff(prior,after,ctx,loc):
    changes={}
    for (n,k),(j,v,c) in loc.items():
        r=after[n][j];assert r[0]==c and abs(r[-1]-prior[n][j][-1])<1.e-9
        q=iou(np.array([r]),ctx[0][n][k:k+1])[0,0]
        changes.setdefault(c,[]).append(q-v)
    summary=lambda x:dict(n=len(x),mean=float(np.mean(x)),up=int((np.array(x)>.01).sum()),down=int((np.array(x)<-.01).sum()))
    result={c:summary(v) for c,v in changes.items()}
    return dict(whole=summary(sum(changes.values(),[])),by_class=result,macro=float(np.mean([v['mean'] for v in result.values()])))


def check(root,keys,methods,interval=True):
    ctx=context();out={}
    for tag in ['three53','two400']:
        ref,edges=load(tag);loc=locations(ref,ctx);b=measure(ref,ctx)
        for key in keys:
            h=read_predictions(root/(key+'.json'));ev=votes(ref,h,edges)
            for mode in methods:
                kw=SCHEMES[mode];p=adjust(ref,ev,ctx[1],**kw)
                m=measure(p,ctx);res=dict(stats=m,delta=delta_metrics(m,b),cfg=kw)
                if not kw.get('rerank') and not kw.get('verify'):res['geometry']=diff(ref,p,ctx,loc)
                if interval:res['paired']=paired(ref,p,ctx)
                print(key,mode,tag,round(m['map50_95'],6),res.get('geometry',{}).get('whole'),res.get('paired'),flush=True)
                out.setdefault((key,mode),{})[tag]=res
                dump(root/f'stability-{key}-{mode}.json',out[key,mode])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('--keys',nargs='+',required=True)
    p.add_argument('--methods',nargs='+',default=['concur_high']);p.add_argument('--skip-ci',action='store_true')
    a=p.parse_args();check(BUILD/a.name,a.keys,a.methods,not a.skip_ci)
