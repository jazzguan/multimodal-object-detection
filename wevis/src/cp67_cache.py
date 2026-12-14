"""CP67: train-only PCA of four WeVis visual layers. No test or label access."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn.functional as F
from cp22_data import BUILD, split, sha, dump, SPLIT
from cp45_panels import read

SRC = BUILD/'cp52-native'
DIR = BUILD/'cp67-tokens-f0-v1'
SHAPES = [(34,60),(16,28),(16,28)]
RANK = 64


def source(name, flip):
    path = SRC/'train'/('mirror' if flip else 'normal')/(name+'.pt')
    x = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    shapes = [(h//2,w//2) for t,h,w in x['grid'].tolist() if t==1]
    assert shapes in (SHAPES, [(11,20)]*3)
    return x, shapes


def unpack(item):
    x, shapes = item
    z = (x['q'].cuda().float()*x['s'].cuda()).flatten(2)
    assert z.shape == (4,sum(h*w for h,w in shapes),2048)
    z *= torch.rsqrt(z.square().mean(-1,keepdim=True)+1e-8)
    return z.split([h*w for h,w in shapes],1)


def fit(names):
    sample = []
    for i,n in enumerate(names):
        for s in unpack(source(n,False)):
            sample.append(s[:,torch.randperm(s.size(1),device='cuda')[:96]])
        if i%32==31:print('PCA fit',i+1,flush=True)
    x = torch.cat(sample,1); del sample
    mu = x.mean(1,keepdim=True);x -= mu
    cov = (x.transpose(1,2)@x)/x.size(1)
    val,vec = torch.linalg.eigh(cov.cpu())
    v = val[:,-RANK:];basis = vec[:,:,-RANK:] / (v[:,None,:]+1e-4).sqrt()
    print('PCA variance fraction', (v.sum(1)/val.sum(1)).tolist(),flush=True)
    return dict(mean=mu.cpu(),basis=basis)


def reduce(item,mu,basis):
    out=[]
    for z,src,dst in zip(unpack(item),item[1],SHAPES,strict=True):
        p = ((z-mu)@basis).permute(0,2,1).reshape(1,4*RANK,*src)
        if src!=dst:p=F.interpolate(p,size=dst,mode='bilinear',align_corners=False)
        out.append((p[0]*22).clamp(-127,127).round().to(torch.int8))
    return out


def main():
    torch.set_num_threads(5);torch.manual_seed(6719)
    _,tr,va=split();tr=sorted(tr);va=sorted(va)
    cfg=read(SRC/'config.json');assert cfg['rgb']==1920 and cfg['ir_depth']==896 and cfg['color'] and cfg['block']==64
    fit_ids=np.random.default_rng(6719).choice(tr,128,replace=False).tolist()
    conf=dict(source=cfg,split=sha(SPLIT),fit=fit_ids,script=sha(__file__),rank=RANK)
    DIR.mkdir(exist_ok=True);meta=DIR/'config.json';path=DIR/'pca.pt'
    if meta.exists():assert read(meta)==conf
    else:dump(meta,conf)
    if not path.exists():
        state=fit(fit_ids);torch.save(state,path.with_suffix('.tmp'));path.with_suffix('.tmp').replace(path)
    state=torch.load(path,weights_only=True);mu,basis=[state[k].cuda() for k in ('mean','basis')]
    start=time.time();num=0;steps=[]
    with ThreadPoolExecutor(3) as ex:
        for flip,names in [(False,tr+va),(True,tr)]:
            for i in range(0,len(names),32):
                group=names[i:i+32];file=DIR/f'part{len(steps):03}.pt';steps.append(file.name)
                if not file.exists():
                    parts=[reduce(item,mu,basis) for item in ex.map(lambda n:source(n,flip),group)]
                    data=[torch.stack(x).cpu() for x in zip(*parts)]
                    assert all((x.abs().sum((1,2,3))>0).all() for x in data)
                    torch.save(dict(names=group,flip=flip,tensors=data),file.with_suffix('.tmp'));file.with_suffix('.tmp').replace(file)
                num+=len(group);rec=dict(count=num,total=len(tr)*2+len(va),seconds=round(time.time()-start,2),peak=round(torch.cuda.max_memory_allocated()/2**20))
                dump(DIR/'state.json',rec)
                if num%320==0 or num==32:print(rec,flush=True)
    dump(DIR/'complete.json',dict(parts=steps,pca=sha(path),config=sha(meta)));print('READY',rec,flush=True)

if __name__=='__main__':main()
