"""Run CP22 on frozen CP21b detections. Never read labels in the inference path."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import gzip
import json
import time
import numpy as np
import torch
from cp22_data import CACHE, SPLIT, ROOT, WV, read_image, sha, split
from cp22_refiner import Boundary, center, corners, crop


def read_predictions(path):
    path=Path(path)
    opener=gzip.open if path.suffix=='.gz' else open
    with opener(path,'rt',encoding='utf-8-sig') as f: rows=json.load(f)
    out={Path(k).stem:v for k,v in rows.items()}
    if len(rows)!=len(out): raise ValueError('Repeated image stems')
    for n,rr in out.items():
        a=np.array(rr,dtype=float).reshape(-1,6)
        if (not np.isfinite(a).all() or (a[:,0]!=a[:,0].astype(int)).any() or (a[:,0]<0).any() or
              (a[:,0]>11).any() or (a[:,1:]<0).any() or (a[:,1:]>1.000001).any() or (a[:,3:5]<=0).any()):
            raise ValueError(f'Expected normalized WeVis rows in {n}')
    return out


def load_model(path,device):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    cfg=ck['args']
    if cfg['split_sha256']!=sha(SPLIT): raise ValueError('Split mismatch')
    if cfg['salt']!='cp22-v1': raise ValueError(cfg['salt'])
    cls=Boundary
    if cfg.get('architecture')=='precise25':
        from cp25_precise import Precise
        from cp23_verifier import PRETRAINED_SHA
        if cfg['encoder_sha']!=PRETRAINED_SHA:raise ValueError('Mismatched DINOv3')
        cls=Precise
    model=cls(cfg['side'],pretrained=False,sensors=not cfg['rgb'])
    model.load_state_dict(ck['ema'],strict=True)
    return model.to(device=device,memory_format=torch.channels_last).eval()


@torch.inference_mode()
def predict_batch(model,x,c,flip=True):
    if flip:
        x=torch.cat([x,x.flip(2)],0)
        c=c.repeat(2)
    d,_,q,s=model(x,c)
    if flip:
        dn,df=d.chunk(2)
        sn,sf=s.chunk(2)
        df=df[:,[2,1,0,3]]*df.new_tensor([-1,1,-1,1])
        # Uncertainty includes direction disagreement, in fractions of box width or height.
        s=(sn+sf[:,[2,1,0,3]]+(dn-df).abs())*.5
        d=(dn+df)*.5
        q=sum(q.chunk(2))*.5
    return torch.cat([d,s,q[:,None]],dim=1).cpu().numpy()


def raw_outputs(predictions,checkpoint,*,test=False,batch=96,flip=True,device='cuda'):
    torch.set_num_threads(4)
    model=load_model(checkpoint,device)
    names=sorted(predictions)
    if test:
        directory=ROOT/'data/Test1000'
        paths={p.stem:p.name for p in (directory/'visible').iterdir() if p.suffix.lower() in ('.jpg','.jpeg','.png')}
        if len(paths)!=1000 or set(names)!=set(paths): raise ValueError('Expected Test1000')
    else:
        paths,_,val=split()
        if not set(names)<=set(val): raise ValueError('Evaluation must be a subset of Fold 0')
    def patches(n):
        if not predictions[n]:return []
        if test: image=read_image(directory,paths[n])
        else: image=np.load(CACHE/(n+'.npy'),mmap_mode='r',allow_pickle=False)
        return [(n,int(r[0]),crop(image,r[1:5],model.side)) for r in predictions[n]]
    results={n:[] for n in names}
    start=time.time()
    def flush(block):
        x=torch.as_tensor(np.stack([r[2] for r in block]),device=device)
        c=torch.tensor([r[1] for r in block],device=device,dtype=torch.long)
        vals=predict_batch(model,x,c,flip)
        if not np.isfinite(vals).all(): raise ValueError('Nonfinite model output')
        for (n,_,_),v in zip(block,vals,strict=True):results[n].append(v.tolist())
    with ThreadPoolExecutor(max_workers=4) as ex:
        todo=[]
        for j in range(0,len(names),32):
            for got in ex.map(patches,names[j:j+32]):
                todo.extend(got)
                while len(todo)>=batch:
                    flush(todo[:batch])
                    del todo[:batch]
            if j%160==0:print(f'CP22 {min(j+32,len(names))}/{len(names)}, {time.time()-start:.1f}s',flush=True)
        if todo:flush(todo)
    if any(len(results[k])!=len(predictions[k]) for k in names): raise ValueError('Mismatched rows')
    return results


def correct(predictions,outputs,*,blend=.5,quality=0.,adaptive=False):
    if not 0<=blend<=1 or not 0<=quality<=10:raise ValueError('Invalid adjustment')
    out={}
    for n,rows in predictions.items():
        if not rows:
            out[n]=[]
            continue
        vals=np.array(outputs[n],dtype=float)
        src=np.array(rows,dtype=float)
        if vals.shape!=(len(src),9): raise ValueError(n)
        sides=corners(src[:,1:5])
        s=vals[:,4:8]
        delta=vals[:,:4].clip(-.20,.20)*blend
        if adaptive: delta*=np.clip(.046/(s+.005),.20,1.)
        if blend:
            shifted=(sides+delta*np.tile(src[:,3:5],(1,2))).clip(0,1)
            valid=(shifted[:,2:]>shifted[:,:2]).all(1)
            src[valid,1:5]=center(shifted[valid])
        if quality:
            src[:,5]*=np.exp(quality*(vals[:,8]-1))
        if not np.isfinite(src).all():raise ValueError(n)
        out[n]=sorted(src.tolist(),key=lambda r:-r[5])
    return out
