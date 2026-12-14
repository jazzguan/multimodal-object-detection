"""CP54: learn scene-conditional category and count priors from training triplets."""
from __future__ import annotations
import numpy as np
import os
from cp22_data import split,BUILD,WV,dump,CACHE,sha,SPLIT
from cp45_panels import read,arr,iou,DEST,truth
from pool_metrics import map_on
from pathlib import Path
D=BUILD/'cp54'


def gram(train,query,fit):
    assert set(train).isdisjoint(query)
    ids=fit['names'].tolist();idx={n:i for i,n in enumerate(ids)}
    x=fit['v'][[idx[n] for n in train+query]].astype(np.float32);n=len(train)
    x-=x[:n].mean(0);x/=np.linalg.norm(x,axis=-1,keepdims=True).clip(1e-6)
    w=np.sqrt(np.outer([.68,.20,.12],[.15,.15,.32,.38])).astype('f');x=(x*w[None,:,:,None]).reshape(len(x),-1)
    return (x@x[:n].T).clip(-1.,1.)


def prior(near,train,query,annotations):
    counts=np.array([np.bincount([int(x[0]) for x in annotations[n]],minlength=12) for n in train])
    n=len(train);q=len(query);th=np.array([1,2,3,5,8,12,20,32]);tags=(counts[:,:,None]>=th).reshape(n,-1).astype(float)
    K=near.astype(float);sim=K[n:];ix=np.argsort(-sim,axis=1)[:,:36]
    a=np.take_along_axis(sim,ix,axis=1);w=np.exp((a-a[:,:1])/.051);w/=w.sum(1,keepdims=True)
    knn=np.sum(tags[ix]*w[:,:,None],1);freq=tags.mean(0)
    # Fit multi-output kernel ridge, with a nonlinear term isolating the nearest scenes.
    kernel=.52*K+.48*np.exp(3.5*(K-1.))
    pred=freq+kernel[n:]@np.linalg.solve(kernel[:n]+.22*np.eye(n),tags-freq)
    trust=np.clip((a[:,:1]-.6)*2.1,.08,.72)
    mix=trust*knn+(1-trust)*pred
    def to_p(x):return x.clip(0,1).reshape(q,12,-1)
    return dict(nn=to_p(knn),kernel=to_p(pred),mix=to_p(mix),similar=a[:,0],base=freq.reshape(12,-1),thresholds=th)


def rescore(rows,prior,th,alpha=.45,card=True):
    x=arr(rows);strong=[]
    for i,row in enumerate(x):
        c=int(row[0]);rank=1
        if card and i:
            others=x[:i][x[:i,0]==c]
            if len(others):
                overlap=iou(x[i:i+1],others)[0];rank+=np.sum(np.minimum(1.,others[:,5]/.22)*(overlap<.42))
        ph=float(np.interp(rank,th,prior[c]));prob=.18+.82*ph
        row[5]=max(1e-7,row[5]*prob**alpha)
    return sorted(x.tolist(),key=lambda z:-z[5])


def sets():
    for key,path in [('orig',BUILD/'fold0/two400.json'),('three',BUILD/'fold0/three53.json'),('strong',DEST/'strong-two400.json'),('strong53',DEST/'strong-three53.json'),('cp24',BUILD/'cp24-rank/all-65-two400.json'),('cp24T',BUILD/'cp24-rank/all-65-three53.json')]:
        yield key,read(path)

def validate():
    meta,tr,va=split();tr=sorted(tr);va=sorted(va);gt=truth();D.mkdir(exist_ok=True)
    labels={n:t['labels'] for n,t in read(CACHE/'fit.json')['images'].items()};assert set(labels)==set(tr)
    sim=gram(tr,va,np.load(BUILD/'cp41/train.npz'));v=prior(sim,tr,va,labels);np.savez(D/'holdout.npz',names=va,**v)
    idx={n:i for i,n in enumerate(va)};out={}
    for key,p in sets():
        ids=sorted(p);m=map_on(p,gt,ids);out[key]={'reference':m}
        for kind,card in [('mix',False),('mix',True),('kernel',False),('nn',False)]:
            q={n:rescore(p[n],v[kind][idx[n]],v['thresholds'],card=card) for n in ids}
            a=map_on(q,gt,ids);diff=[a[k]-m[k] for k in ['map50_95','map50','map75']]
            cls={i:z['ap']-m['per_class'][i]['ap'] for i,z in a['per_class'].items()}
            print(key,kind,card,np.round(diff,5),'common',round(np.mean([s for i,s in cls.items() if i not in [1,7,10,11]]),5),flush=True)
            out[key][kind+str(card)]=dict(metrics=a,diff=diff,classes=cls)
        dump(D/'measure.json',out)
if __name__=='__main__':validate()
