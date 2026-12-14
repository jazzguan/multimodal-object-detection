"""Estimate the contribution of view registration, holding confidence and object count fixed."""
import json,numpy as np
from cp22_data import BUILD,dump,sha,ROOT
from cp25_geometry import corners,center
from cp30_fusion import iou
from pool_metrics import map_on
from fuse_teammate import read_gt
D=BUILD/'cp41'


def move(rows,ev,agree=.77,blend=.5):
    out=np.array(rows,dtype=float).reshape(-1,6);changed=[]
    for i,(box,obs) in enumerate(zip(out,ev,strict=True)):
        if not obs:continue
        a=np.array(obs);quality=.5*a[:,4]+.25*a[:,5]+.25*a[:,6]-.17*a[:,7]
        w=((quality-agree)/(.97-agree)).clip(0.,1.)**1.5
        if w.sum()<.02:continue
        loc=np.average(a[:,:4],weights=w,axis=0)
        gap=np.abs(a[:,:4]-loc).mean(1)
        w/=1+(gap/.06)**2
        z=np.average(a[:,:4],weights=w,axis=0)
        factor=blend*min(w.sum()*2,1.)
        xy=box[1:5]+factor*z*np.tile(box[3:5],2)
        box[1:5]=center(corners(xy[None]).clip(0.,1.))[0];changed.append(i)
    return out.tolist(),changed


def evaluate(tag):
    src=BUILD/'fold0'/(tag+'.json');base=json.loads(src.read_text());e=json.loads((D/(tag+'-warps.json')).read_text());assert sha(src)==e['source']
    gt={n:read_gt(ROOT/'data/Train2000/labels'/(n+'.txt')).astype('f').astype(float) for n in base}
    raw=map_on(base,gt,sorted(base));report={'base':raw}
    for cutoff in [.77,.65,.87]:
        p={};changes=[];shifts=[]
        for n in base:
            p[n],ix=move(base[n],e['rows'][n],cutoff)
            if not ix:continue
            a,b=np.array(base[n])[ix],np.array(p[n])[ix];changes.extend(a[:,0].tolist());g=gt[n]
            q=lambda x:(iou(x,g)*(x[:,None,0]==g[None,:,0])).max(1,initial=0)
            shifts.extend(np.c_[q(a),q(b)].tolist())
        m=map_on(p,gt,sorted(p));change=np.bincount(np.asarray(changes,int),minlength=12);d=np.asarray(shifts,float).reshape(-1,2)
        print(tag,cutoff,len(changes),round(m['map50_95']-raw['map50_95'],6),round(m['map75']-raw['map75'],6),change.tolist(),(d>=.9).sum(0).tolist(),flush=True)
        report[cutoff]=dict(m=m,counts=change.tolist(),shifts=shifts)
    dump(D/(tag+'-summary.json'),report)

if __name__=='__main__':
    for tag in ['two400','three53']:evaluate(tag)
