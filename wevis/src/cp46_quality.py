"""Estimate the probability that a real proposal survives stringent IoU thresholds.
Use two reflected views and retain the original #47 positions for all ranking experiments.
"""
import argparse, time
import torch, numpy as np
from cp46_predict import restore,infer,move
from cp45_panels import BUILD,DEST,read,arr,truth,evaluate,dump,WV
from cp22_data import sha


def score(p,detail,which):
    pred={}
    for n,r in p.items():
        a=arr(r);v=np.array(detail[n]).reshape(-1,12);assert len(a)==len(v)
        if not len(a):pred[n]=[];continue
        err=np.abs(v[:,:4]).clip(0,.22);u=v[:,4:8];risk=v[:,8:12];s=a[:,5]
        # Conditional on each box, calibrate relative to an ordinary correctly localized instance.
        # Quadratic disagreement reduces the impact of very small adjustments.
        if which=='disagree':t=np.sqrt(.025**2+err**2)
        elif which=='uncertain':t=(u+risk)*.5
        elif which=='mixed':t=np.sqrt((.5*(u+risk))**2+(.7*err)**2)
        elif which=='quality':t=risk
        elif which=='spread':t=u
        else:raise ValueError(which)
        uncertainty=np.mean(t,1);penalty=np.clip(uncertainty-.035,-.028,.15)
        a[:,5]=np.where(v[:,4]>0,np.clip(s*np.exp(-6*penalty),1e-7,.999999),s)
        pred[n]=sorted(a.tolist(),key=lambda z:-z[-1])
    return pred


def run(a):
    torch.set_num_threads(3);torch.cuda.set_per_process_memory_fraction(.23);folder=BUILD/a.name;g=truth();rep={};t0=time.time();model=None
    for title,path in [('tm',BUILD/'fold0/three53.json'),('base',BUILD/'fold0/two400.json'),('strong',DEST/'strong-two400.json')]:
        p=read(path);f=folder/f'votes-{title}-e{a.epoch}.json';spec=dict(model=sha(folder/f'e{a.epoch}.pt'),proposals=sha(path),cut=.009,flip=True)
        if f.exists():
            cached=read(f);assert cached['spec']==spec;d=cached['d']
        else:
            if model is None:model=restore(folder,a.epoch)
            d=infer(model,p,a.batch,flip=True,cut=.009);dump(f,dict(spec=spec,d=d))
        base=evaluate(p,g);obj=rep[title]={}
        for label in ['disagree','uncertain','mixed','quality','spread','move']:
            q=move(p,d) if label=='move' else score(p,d,label)
            m=evaluate(q,g);delta=[m[k]-base[k] for k in ('primary','alternative','ap50','ap75','ap90')]
            print(title,label,round(m['primary'],6),np.round(delta,5),round(time.time()-t0,1),flush=True)
            obj[label]=dict(result=m,delta=delta,byclass={c:r['ap'][0]-base['per_class'][c]['ap'][0] for c,r in m['per_class'].items()})
        dump(folder/f'scores-e{a.epoch}.json',rep)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',default='cp46-detail-f0');p.add_argument('--epoch',type=int,default=8);p.add_argument('--batch',type=int,default=28);run(p.parse_args())
