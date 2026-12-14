"""Region and context probes on frozen, aligned RGB/IR/D tokens from WeVisOne."""
import json, argparse, time, os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from cp45_panels import read, arr, BUILD, DEST, WV, iou, truth, dump
from cp22_data import SPLIT,sha,split,CACHE
from cp25_geometry import corners,center
D=BUILD/'cp49';V=BUILD/'cp32-color-1280-512'


def mined():
    doc=read(D/'mine-e4.json');assert doc['spec']['split']==sha(SPLIT)
    p=doc['records'];meta=read(CACHE/'fit.json')['images'];assert set(meta)==set(p)==set(split()[1])
    rng=np.random.default_rng(4901);out={};targets={}
    for n in sorted(p):
        g=np.unique(np.asarray(meta[n]['labels'],float).reshape(-1,5),axis=0);a=arr(p[n])
        # Keep a cross-section of true negatives, not 60 nearly identical queries.
        overlap=iou(a,a)*(a[:,None,0]==a[None,:,0]);novel=np.tril(overlap,-1).max(1,initial=0)<.76
        ids=np.where(novel)[0];keep=ids[:20].tolist()
        if len(ids)>20:keep+=rng.choice(ids[20:],min(len(ids)-20,5),replace=False).tolist()
        a=a[keep];gt_box=corners(g[:,1:]);wh=np.tile(g[:,3:],2);jitter=gt_box+wh*rng.normal(0,.055,size=wh.shape).clip(-.15,.15)
        z=np.column_stack((g[:,0],center(jitter.clip(0,1)),np.ones(len(g))))
        r=np.vstack((a,z));q=iou(r,g);same=q*(r[:,None,0]==g[None,:,0]);q0=same.max(1,initial=0)
        best=q.max(1,initial=0);cl=np.where(best>.45,g[q.argmax(1),0],12) if len(g) else np.full(len(r),12)
        y=np.c_[cl,q0,best,np.arange(len(r))>=len(a)]
        out[n]=r.tolist();targets[n]=y.tolist()
    return out,targets


def groups(tag):
    if tag=='fit':return mined()
    if tag=='test':
        from zipfile import ZipFile
        from replay_cp24 import parse
        with ZipFile(BUILD.parent/'47/results.zip') as z:p=parse(z)
        assert len(p)==1000
        return p,None
    path={'two400':BUILD/'fold0/two400.json','three53':BUILD/'fold0/three53.json','strong':DEST/'strong-two400.json','strong53':DEST/'strong-three53.json'}[tag]
    p=read(path);assert set(p)<=set(split()[2]);return p,None


def visual(n,tag):
    return torch.load(V/('test' if tag=='test' else 'train')/'normal'/(n+'.pt'),weights_only=True,map_location='cpu')


@torch.inference_mode()
def gather(features,rows):
    device='cuda';hws=features['grid'][:,1:]//2;counts=hws.prod(1).tolist()
    tok=features['visual'].to(device,non_blocking=True).float();parts=tok.split(counts,1)
    x=torch.as_tensor(np.asarray(rows)[:,1:5],device=device,dtype=torch.float32)
    packed=[]
    for j,(f,wh) in enumerate(zip(parts,hws,strict=True)):
        h,w=wh.tolist();u=torch.arange(w,device=device)+.5;v=torch.arange(h,device=device)+.5
        nw=x[:,2]*w;nh=x[:,3]*h;cx=x[:,0]*w;cy=x[:,1]*h
        def window(s,pad):
            # Integrate a Gaussian over every token cell, even for tiny proposals.
            def axis(a,c,d):
                z=(a[None]-c[:,None]);sigma=(d*s+pad)[:,None]
                return torch.erf((z+.5)/sigma)-torch.erf((z-.5)/sigma)
            mass=(axis(v,cy,nh)[:,:,None]*axis(u,cx,nw)[:,None,:]).flatten(1)
            return mass/mass.sum(1,keepdim=True).clamp_min(1.e-8)
        focus=window(.39,.16);wide=window(.89,.68)
        f=f/(f.square().mean(-1,keepdim=True)+.008).sqrt()
        if j==0:
            inner=focus@f;halo=wide@f
            packed.extend([inner[0],inner[3],inner[2],inner[1],inner[0]-halo[0],inner[3]-halo[3],halo[0],f[0].mean(0).expand(len(x),-1)])
        else:
            inner=focus@f[[0,3]];packed.extend([inner[0],inner[1]])
    z=torch.stack(packed,1);z=torch.nn.functional.normalize(z,dim=-1,eps=1.e-6)
    return z.half().cpu().numpy()


def materialize(tag):
    torch.set_num_threads(3);t=time.time();D.mkdir(exist_ok=True,parents=True);p,y=groups(tag);names=sorted(p)
    counts=[len(p[n]) for n in names];tot=sum(counts);assert tot
    key=sha(Path(__file__))+sha(SPLIT)+sha(V/'config.json');path=D/f'{tag}-bank.npz'
    if path.exists():
        bank=np.load(path);assert str(bank['key'])==key and bank['names'].tolist()==names;return
    x=np.zeros((tot,12,2048),np.float16);b=np.array([r for n in names for r in p[n]]);targets=np.zeros((len(b),4),'f') if y is None else np.array([r for n in names for r in y[n]],'f')
    start=0
    with ThreadPoolExecutor(3) as pool:
        todo={i:pool.submit(visual,n,tag) for i,n in enumerate(names[:6])}
        for i,n in enumerate(names):
            f=todo.pop(i).result()
            if i+6<len(names):todo[i+6]=pool.submit(visual,names[i+6],tag)
            if p[n]:x[start:start+len(p[n])]=gather(f,p[n]);start+=len(p[n])
            if (i+1)%200==0 or i+1==len(names):print(tag,i+1,len(names),start,round(time.time()-t,1),flush=True)
    assert start==tot and np.isfinite(x).all();tmp=path.with_suffix('.tmp.npz');np.savez(tmp,x=x,rows=b,target=targets,names=names,counts=counts,key=key);tmp.replace(path)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tags',nargs='+');a=p.parse_args()
    for tag in a.tags:materialize(tag)
