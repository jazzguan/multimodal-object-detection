"""Controlled geometric stress test. These numbers are not validation mAP."""
import argparse
from pathlib import Path
import numpy as np
import torch
from cp22_data import BUILD, dump, sha
from cp22_predict import load_model, predict_batch
from cp22_refiner import Samples, center, corners, paired_iou


def stats(iou):
    return dict(avg=float(iou.mean()),match75=int((iou>=.75).sum()),match90=int((iou>=.9).sum()),
                pass_ratio=float((iou[:,None]>=np.arange(50,100,5)/100.).mean()))


def stress(checkpoint):
    net=load_model(checkpoint,'cuda')
    samples=Samples('holdout',net.side)
    ids=np.arange(len(samples.targets))
    out={'checkpoint':str(checkpoint),'sha256':sha(checkpoint),'n':len(ids),'fixed_cases':{}}
    for level in (0.,.025,.055,.105,.16):
        rng=np.random.default_rng(775)
        rows=samples.targets.copy()
        gt=corners(rows[:,2:6])
        z=(.88*rng.normal(size=gt.shape)+.44*np.tile(rng.normal(size=(len(gt),2)),(1,2)))
        p=np.clip(gt+(z*level).clip(-.235,.235)*np.tile(rows[:,4:6],(1,2)),0.,1.)
        rows[:,2:6]=center(p)
        images=samples.render(rows)
        batches=[]
        for i in range(0,len(rows),96):
            x=torch.as_tensor(images[i:i+96],device='cuda')
            c=torch.as_tensor(rows[i:i+96,1],device='cuda',dtype=torch.long)
            batches.append(predict_batch(net,x,c))
        q=np.concatenate(batches)
        base=paired_iou(p,gt)
        diff=q[:,:4].clip(-.2,.2)*np.tile(rows[:,4:6],(1,2))
        group={'input':stats(base),'q_mean':float(q[:,8].mean()),'uncertainty':float(q[:,4:8].mean())}
        if level>0:group['quality_corr']=float(np.corrcoef(q[:,8],base)[0,1])
        for tag,k in [('25',.25),('50',.5),('75',.75),('adaptive',.5*np.clip(.046/(q[:,4:8]+.005),.2,1))]:
            g=paired_iou((p+k*diff).clip(0,1),gt)
            group[tag]=stats(g)
        print('sigma',level,'base,25,50,75,adaptive',*[tuple(round(group[k][j],5) for j in ('avg','pass_ratio')) for k in ('input','25','50','75','adaptive')], 'quality',round(group['q_mean'],5),flush=True)
        out['fixed_cases'][level]=group
    samples.pool.shutdown()
    dump(checkpoint.with_suffix('.stress.json'),out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoints',nargs='+',type=Path)
    torch.set_num_threads(4)
    for path in p.parse_args().checkpoints:
        print(path,flush=True)
        stress(path)
