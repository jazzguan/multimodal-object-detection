"""Detector agreement features, usable in the lightweight scoring notebook."""
from __future__ import annotations
import numpy as np
from cp30_fusion import iou
from cp25_geometry import corners,center


def align(rows,additional):
    a=np.asarray(rows,float).reshape(-1,6);b=np.asarray(additional,float).reshape(-1,6)
    d=iou(a,b);same=a[:,0,None]==b[None,:,0]
    sim=d*same;value=sim*(b[None,:,5]+.03)**.35
    if not len(b):return np.zeros((len(a),17)),np.zeros((len(a),5))
    best=np.argmax(value,1);idx=np.arange(len(a));side=sim[idx,best]
    sc=b[best,5]*(side>.20)
    xy=corners(a[:,1:5]);alt=corners(b[best,1:5])
    change=(alt-xy)/np.tile(a[:,3:5],(1,2)).clip(1e-6)
    change[side<.2]=0
    different=(d*(~same)*b[None,:,5]).max(1)
    higher=(np.tri(len(a),k=-1)@((sim>.5).astype(float)))
    blocked=higher[idx,best]>0
    unique=~blocked&(side>.4)
    terms=[side,sc,sc*side,sim.max(1),different,unique,blocked,
           ((sim>.50)*b[None,:,5]).max(1),((sim>.75)*b[None,:,5]).max(1),
           ((sim>.5)&(b[None,:,5]>.12)).sum(1),abs(change).mean(1),abs(change).max(1),
           (np.abs(change[:,:2]+change[:,2:])).mean(1),*change.T]
    # Capacity limited correction: no large move based on a distant match.
    gain=np.minimum(1,sc/.42)*np.minimum(1,side/.7)*unique
    return np.column_stack(terms),np.column_stack([change.clip(-.14,.14)*gain[:,None],gain])


def select_novel(rows,extra,cut=.025,limit=24):
    a=np.asarray(rows,float).reshape(-1,6);b=np.asarray(extra,float).reshape(-1,6)
    overlap=iou(a,b)*(a[:,0,None]==b[None,:,0]);sim=iou(b,b)*(b[:,0,None]==b[None,:,0])
    admitted=(overlap.max(0,initial=0)<.46)&(b[:,5]>=cut)&(np.tril(sim,-1).max(1,initial=0)<.50)
    return b[admitted][:limit].tolist()


def evidence(base,h2,sizes,leg,det):
    names=[];n_extra=[];features=[];fresh=[];actions=[];candidates={}
    for n in sorted(base):
        rows=base[n];extra=h2[n]
        x,d=align(rows,extra);features.append(x);actions.append(d);names.extend([n]*len(rows))
        novel=select_novel(rows,extra);candidates[n]=novel
        if not novel:continue
        n_extra.extend([n]*len(novel));b=np.asarray(novel,float)
        c,x,y,w,h,s=b.T
        a=align(novel,rows)[0];u=align(novel,leg[n])[0];v=align(novel,det[n])[0]
        d=iou(b,b);np.fill_diagonal(d,0.)
        prior=np.tril(d,-1)
        fresh.append(np.column_stack([s,x,y,np.log(w*h),np.log(w/h),np.arange(len(s)),
                                     np.full(len(s),len(rows)),np.full(len(s),sizes[n][0]>700),
                                     prior.max(1),d.max(1),a[:,:10],u[:,:10],v[:,:10],np.eye(12)[c.astype(int)]]))
    return dict(names=np.asarray(names),features=np.vstack(features),act=np.vstack(actions),extra=candidates,
                novel_names=np.asarray(n_extra),novel_x=np.vstack(fresh) if fresh else np.empty((0,52)))


def post(base,s,ev,revised,added,amount=.6,move=0.,gain=.7):
    i=j=0;out={}
    for n in sorted(base):
        p=np.array(base[n],float).reshape(-1,6);m=len(p)
        d=ev['act'][i:i+m,:4]
        if move and m:
            rect=(corners(p[:,1:5])+move*d*np.tile(p[:,3:5],(1,2))).clip(0,1)
            p[:,1:5]=center(rect)
        p[:,5]=np.clip((1-amount)*s[i:i+m]+amount*revised[i:i+m],1e-6,1.)
        i+=m;rows=p.tolist()
        for r in ev['extra'][n]:
            score=float(added[j])*gain;j+=1
            if score>.006:rows.append([*r[:5],min(score,1.)])
        out[n]=sorted(rows,key=lambda r:-r[5])[:100]
    assert i==len(s)==len(revised) and j==len(added)
    return out
