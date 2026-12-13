"""Multi-view H2 proposals. Keep one vote per view, not per crop or query."""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
from cp22_data import BUILD,dump,sha,SPLIT
from cp30_fusion import iou
from metrics import evaluate_map


def pool(parts,weights,threshold=.54,top=100,cut=.025):
    # Overlapping crops can return the same object more than once. Assign only
    # the highest-quality instance of that object to each model/view pair.
    p=np.asarray([[*r,i] for i,rows in enumerate(parts) for r in rows if r[5]>=cut],float).reshape(-1,7)
    if not len(p):return [],[]
    weights=np.asarray(weights);view=p[:,6].astype(int)
    order=np.argsort(-p[:,5]*weights[view]**.4,kind='stable')
    p=p[order];view=view[order];used=np.zeros(len(p),bool)
    out=[];support=[]
    for c in np.unique(p[:,0]):
        ids=np.flatnonzero(p[:,0]==c);all_iou=iou(p[ids],p[ids])
        for j,index in enumerate(ids):
            if used[index]:continue
            group=ids[(all_iou[j]>=threshold)&~used[ids]]
            used[group]=True
            _,idx=np.unique(view[group],return_index=True);group=group[idx]
            vv=view[group];s=p[group,5];m=weights[vv]*s**1.7
            box=np.average(p[group,1:5],axis=0,weights=m)
            peak=float(s.max());avg=float(np.dot(weights[vv],s)/weights.sum())
            # Avoid the pathological zero contribution of a small target that
            # is visible in only one of the native-resolution views.
            score=.18*peak+.82*avg
            spread=np.average(abs(p[group,1:5]-box)/np.tile(box[2:],2).clip(1e-6),axis=0,weights=m)
            out.append([c,*box,score]);support.append([peak,avg,len(vv),*spread])
    rank=np.argsort(-np.asarray(out)[:,5],kind='stable')[:top]
    return np.asarray(out)[rank].tolist(),np.asarray(support)[rank].tolist()


def load_parts(folder,keys,test=False):
    sources={};fingerprints={}
    for key in keys:
        if key.startswith('val'):
            assert not test
            path=folder/(key+'.json')
        else:
            path=folder/('test' if test else 'views')/(key+'.json')
            info=json.loads(path.with_suffix('.info.json').read_text())
            assert info['spec']['test']==test and sha(path)==info['sha256']
        fingerprints[key]=sha(path);sources[key]=json.loads(path.read_text())
    names=sorted(next(iter(sources.values())))
    assert len(names)==(1000 if test else 400) and all(sorted(p)==names for p in sources.values())
    return names,sources,fingerprints


def combine(folder,key,views,weights,test=False,threshold=.54):
    assert len(views)==len(weights)==len(set(views)) and min(weights)>0
    cfg=json.loads((folder/'config.json').read_text());assert sha(SPLIT)==cfg['split_sha']
    names,src,checks=load_parts(folder,views,test)
    root=folder/'test' if test else folder
    pred={};support={}
    for n in names:
        pred[n],support[n]=pool([src[k][n] for k in views],weights,threshold)
    dump(root/(key+'.json'),pred);dump(root/(key+'.support.json'),support)
    result=dict(views=views,weights=weights,threshold=threshold,hashes=checks,n=len(names),rows=sum(map(len,pred.values())))
    if not test:
        from cp22_data import labels,split
        assert names==sorted(split(cfg['fold'])[2])
        m=evaluate_map([pred[n] for n in names],[labels(n) for n in names]);result['metrics']=m
        print(key,'mAP',*(round(m[t],5) for t in ('map50_95','map50','map75')),flush=True)
    dump(root/(key+'.config.json'),result)
    return pred


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('--key',required=True)
    p.add_argument('--views',nargs='+',required=True);p.add_argument('--weights',nargs='+',type=float)
    p.add_argument('--test',action='store_true');p.add_argument('--threshold',type=float,default=.54)
    a=p.parse_args();combine(BUILD/a.name,a.key,a.views,a.weights or [1.]*len(a.views),a.test,a.threshold)
