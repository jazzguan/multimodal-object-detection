"""Estimate semantic support by independent image instances, never by file identity."""
from pathlib import Path
import json, argparse
import numpy as np
from cp45_panels import arr,read,truth,evaluate,BUILD,DEST,WV,dump
from cp22_data import sha,SPLIT
D=BUILD/'cp47';OUT=BUILD/'cp28-vectors'


def whiten(v,mu):
    x=v.astype(np.float32)-mu
    x/=np.maximum(1.e-6,np.linalg.norm(x,axis=-1,keepdims=True))
    w=np.sqrt(np.outer([.10,.26,.64],[.55,.30,.15])).reshape(1,9,1).astype(np.float32)
    return (x*w).reshape(len(x),-1)


def compute(table,query,cl,shape,full=False):
    # The labelled bank also provides a null model: high visual similarity to
    # many categories is weaker evidence than a distinctive same-class match.
    x=table['x'];r=table['rows'];names=table['names'];assert str(table['split'])==sha(SPLIT)
    if full:
        more=np.load(D/'holdout.npz',allow_pickle=False);assert str(more['split'])==sha(SPLIT) and not set(names)&set(more['names'])
        x=np.vstack([x,more['x']]);r=np.vstack([r,more['rows']]);names=np.r_[names,more['names']]
    mu=x.astype(np.float32).mean(0,keepdims=True);base=whiten(x,mu);u=whiten(query,mu)
    lab=r[:,0].astype(int);cat=np.unique(lab);assert len(cat)==12;ind=[np.flatnonzero(lab==c) for c in cat]
    # Compute per-class neighbourhood log evidence, keeping aspect cues weak.
    ratio=np.log(r[:,3]/r[:,4]);size=np.log(r[:,3]*r[:,4]);groups=[]
    for j in range(0,len(u),256):
        sl=slice(j,j+256);v=u[sl]@base.T;cls=cl[sl];w,h=shape[sl].T
        aspect=abs(np.log(w/h)[:,None]-ratio[None]).clip(0,1.1)
        area=abs(np.log(w*h)[:,None]-size[None]).clip(0,2.)
        score=v-.056*aspect-.014*area
        stats=[]
        for ids in ind:
            p=score[:,ids];k=min(5,len(ids));best=np.partition(p,-k,axis=1)[:,-k:]
            stats.append(.5*best.max(1)+.5*best.mean(1))
        s=np.asarray(stats).T;rows=np.arange(len(s));same=s[rows,cls];s[rows,cls]=-5;alt=s.max(1)
        groups.append(np.c_[same,alt,same-alt,s.argmax(1),v.max(1)])
    return np.vstack(groups)


def rank(p,v,which):
    same,alt,margin,other,raw=v.T
    gate=np.clip(.6*(same-.40)+.85*(margin-.05),-.55,.48)
    delta={'agree':gate,'absolute':same-.5,'conflict':np.minimum(margin-.04,0.),'contrast':np.clip(margin,-.30,.30)}[which]
    scores=np.array([r[5] for n in sorted(p) for r in p[n]])
    new=scores*np.exp(delta*1.6);new=new/(1+new-scores)
    result={};i=0
    for n in sorted(p):
        x=arr(p[n]);x[:,5]=new[i:i+len(x)];i+=len(x);result[n]=sorted(x.tolist(),key=lambda r:-r[5])
    assert i==len(v);return result


def run():
    g=truth();table=np.load(D/'fit.npz',allow_pickle=False);rep={}
    for tag in ['two400','three53']:
        source=BUILD/'fold0'/(tag+'.json');p=read(source);source_vec=OUT/(tag+'-192.npz');data=np.load(source_vec,allow_pickle=False)
        assert data['names'].tolist()==sorted(p) and data['counts'].tolist()==[len(p[n]) for n in sorted(p)]
        assert str(data['inputs'])==sha(source) and str(data['encoder'])==str(table['encoder']) and not set(table['names'])&set(p)
        path=D/(tag+'-votes.npz');doc=rep[tag]={};key=sha(D/'fit.npz')+sha(source_vec)+sha(__file__)
        if path.is_file() and str(np.load(path)['key'])==key:v=np.load(path)['v']
        else:
            b=arr([r for n in sorted(p) for r in p[n]]);v=compute(table,data['x'],b[:,0].astype(int),b[:,3:5]);np.savez(path,v=v,key=key)
        base=evaluate(p,g)
        for k in ['agree','absolute','conflict','contrast']:
            q=rank(p,v,k);s=evaluate(q,g);delta=[s[m]-base[m] for m in ('primary','alternative','ap50','ap75','ap90')]
            classes={i:t['ap'][0]-base['per_class'][i]['ap'][0] for i,t in s['per_class'].items()};doc[k]=dict(res=s,delta=delta,classes=classes)
            print(tag,k,round(s['primary'],6),np.round(delta,5),np.round(list(classes.values()),3),flush=True)
        dump(D/'verification.json',rep)

if __name__=='__main__':
    import sys
    sys.path.insert(0,str(BUILD/'deps'))
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=4):run()
