"""Clean comparative evaluation of CP49 across different proposal sources."""
import argparse
import numpy as np
from cp45_panels import arr,read,BUILD,dump,evaluate,truth
from cp49_features import D,groups
from pool_metrics import map_on


def update(p,v,mode='joint',gain=.5):
    ok,q,prec,high,cls,bg,top=v.T
    prob={'joint':.3*ok+.5*q+.2*cls,'ok':ok,'semantic':cls,'precision':(prec+.5*q+.5*high)/2,'conflict':(1.-np.maximum(top-cls,0.)),'quality':q}[mode]
    scores=np.array([r[-1] for n in sorted(p) for r in p[n]]);den=(.1+prob)/.65
    new=scores*den**gain
    new=np.clip(new/(1+new-scores),1.e-7,.999999);ret={};i=0
    for n in sorted(p):
        x=arr(p[n]);x[:,5]=new[i:i+len(x)];i+=len(x);ret[n]=sorted(x.tolist(),key=lambda r:-r[-1])
    assert i==len(v);return ret


def run(a):
    root=D/a.name;gt=truth();res={};vs=[np.load(root/f'votes-e{i}.npz') for i in a.epochs]
    for tag in ('two400','three53','strong','strong53'):
        p=groups(tag)[0];ids=sorted(p);b=map_on(p,gt,ids);d=res[tag]={}
        votes=np.mean([v[tag] for v in vs],axis=0);assert np.isfinite(votes).all()
        for key in ['joint','ok','semantic','precision','conflict','quality']:
            q=update(p,votes,key,a.gain);m=map_on(q,gt,ids);delta=[m[k]-b[k] for k in ('map50_95','map50','map75')];cl={i:t['ap']-b['per_class'][i]['ap'] for i,t in m['per_class'].items()};d[key]=dict(m=m,delta=delta,classes=cl)
        print(tag,round(b['map50_95'],5),[(k,round(v['delta'][0],5)) for k,v in d.items()],flush=True)
    dump(root/('report-'+'-'.join(map(str,a.epochs))+f'-g{a.gain}.json'),res)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',default='semantic-v1');p.add_argument('--epochs',type=int,nargs='+',default=[5,9,14,18]);p.add_argument('--gain',type=float,default=.5);run(p.parse_args())
