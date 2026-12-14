"""Evaluate independent generation and marginal coverage vs existing WeVis views."""
import argparse,json
import numpy as np
from cp22_data import BUILD,split,dump
from cp30_fusion import iou
from cp29_compare import load
from pool_metrics import map_on
from fuse_teammate import read_gt
from cp22_data import ROOT,WV


def as_boxes(records,local=False,shift=0.):
    ret={}
    for n,s in records.items():
        if not s['complete']:raise ValueError('Truncated answer: '+n)
        rows=[]
        for r in s['rows']:
            c,x,y,w,h,score=r['box'];delta=np.array(r['shift'])*shift*.001
            x1,y1,x2,y2=np.clip(np.array([x-w/2,y-h/2,x+w/2,y+h/2])+delta,0,1)
            if min(x2-x1,y2-y1)<1e-6:continue
            if local:score=np.sqrt(score*r['local'])*np.clip((w*h/.01)**.18,.2,1.)
            rows.append([int(c),(x1+x2)/2,(y1+y2)/2,x2-x1,y2-y1,float(np.clip(score,1.e-6,1.))])
        ret[n]=sorted(rows,key=lambda r:-r[5])[:100]
    return ret


def cover(p,gt):
    hits=[]
    for n,g in gt.items():
        a=np.array(p[n]).reshape(-1,6);ov=iou(a,g)*(a[:,None,0]==g[None,:,0]);hits.extend(ov.max(0,initial=0))
    return np.asarray(hits)


def compare(dest,subset=None):
    doc=load(dest);assert doc['spec']['split']=='val'
    images=sorted(doc['records']);assert set(images)<=set(split()[2]);assert subset is None or len(images)==subset
    gt={n:read_gt(ROOT/'data/Train2000/labels'/(n+'.txt')).astype('f').astype(float) for n in images}
    prior=load(BUILD/'fold0/two400.json');vlm=load(WV/'fold0/vlm_cp21b_cp9_val400.json')
    old=cover(prior,gt);alone=cover(vlm,gt);report={}
    for k,p in [('prior',prior),('teamVLM',vlm),('native',as_boxes(doc['records'])),('mass',as_boxes(doc['records'],True,.8))]:
        m=map_on(p,gt,images);b=cover(p,gt);t=np.array([.5,.75,.9]);new=b[:,None]>=t
        m.update(images=len(images),gt=len(b),pred=sum(len(p[n]) for n in images),hits=new.sum(0).tolist(),
                 gain=(new&(old[:,None]<t)).sum(0).tolist(),gain_vs_vlm=(new&(alone[:,None]<t)).sum(0).tolist())
        report[k]=m
        print(k,len(images),m['gt'],m['pred'],*[round(m[v],5) for v in ['map50_95','map50','map75']],m['hits'],m['gain'],m['gain_vs_vlm'],flush=True)
    dump(dest.with_suffix('.evaluation.json'),report)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',default='cp32-ground-v1');p.add_argument('--checkpoint',required=True)
    p.add_argument('--limit',type=int);p.add_argument('--view',default='n');p.add_argument('--mode',default='greedy');a=p.parse_args()
    prefix=f'probe-{a.limit}-' if a.limit else ''
    compare(BUILD/a.name/'decode'/a.checkpoint/f'{prefix}val-{a.view}-{a.mode}.json',a.limit or 400)
