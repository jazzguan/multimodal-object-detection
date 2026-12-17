"""Estimate the likelihood of a true boundary at each *native pixel* of a multimodal strip."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn

HERE=Path(__file__).resolve().parent
BASE=HERE.parent/'build/cp22'
CACHE=BASE/'triplets-v1'
RUN=BASE/'cp70-native'
R=12
PAD=6
K=24
SIGN=np.array([-1,-1,1,1])


def strips(image,rows,gen=None):
    # Pixel k lies between samples k-1 and k. Outside is always on the right.
    h,w=image.shape[:2]
    a=np.asarray(rows)
    lo=(a[:,1:3]-a[:,3:5]/2)*[w,h]
    hi=(a[:,1:3]+a[:,3:5]/2)*[w,h]
    boundary=np.c_[lo,hi]
    pivot=np.rint(boundary).astype(int)
    delta=np.zeros_like(pivot)
    if gen is not None:
        delta=gen.integers(-R,R+1,size=pivot.shape)
        pivot-=delta*SIGN
        pad=gen.normal(0,.055,(len(a),2,2)).clip(-.14,.14)*(hi-lo)[:,None]
        lo=lo+pad[:,0]
        hi=hi+pad[:,1]
    t=(np.arange(K)+.5)/K
    along=np.floor(lo[:,:,None]+(hi-lo)[:,:,None]*t).astype(int)
    across=pivot[:,:,None]+SIGN[None,:,None]*np.arange(-R-PAD,R+PAD+1)[None,None,:]
    across-=(SIGN<0)[None,:,None]
    x=np.empty((len(a),4,K,across.shape[2],5),np.uint8)
    for i in range(4):
        j=i%2
        u=across[:,i,None,:]
        v=along[:,1-j,:,None]
        xx,yy=(u,v) if j==0 else (v,u)
        x[:,i]=image[yy.clip(0,h-1),xx.clip(0,w-1)]
    return x.reshape(-1,K,x.shape[3],5),delta.ravel()+R,boundary


def build():
    from cp22_data import split
    _,train,val=split()
    assert not set(train)&set(val)
    meta=json.loads((CACHE/'fit.json').read_text())['images']
    assert set(meta)==set(train)
    def sample(n):
        a=np.unique(np.array(meta[n]['labels'],float).reshape(-1,5),axis=0)
        if not len(a):
            return None
        im=np.load(CACHE/(n+'.npy'),mmap_mode='r')
        return strips(im,a,np.random.default_rng(int.from_bytes(n.encode(),'little')+7000))[:2]
    with ThreadPoolExecutor(max_workers=5) as pool:
        data=[v for v in pool.map(sample,sorted(train)) if v is not None]
    return tuple(np.concatenate(z) for z in zip(*data))


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        def block(c,d,s):
            return nn.Sequential(nn.Conv2d(c,d,(3,3),stride=(s,1),padding=(1,0),bias=False),
                                 nn.BatchNorm2d(d),nn.SiLU())
        self.body=nn.Sequential(block(10,24,1),block(24,32,2),block(32,32,1),
                                block(32,48,2),block(48,48,1),block(48,64,2))
        self.head=nn.Sequential(nn.Conv1d(128,48,1),nn.SiLU(),nn.Conv1d(48,1,1))

    def forward(self,x):
        x=x.permute(0,3,1,2).float()/255
        z=x-x.mean((2,3),keepdim=True)
        z=(z*torch.rsqrt(z.square().mean((2,3),keepdim=True)+.002)).clamp(-4,4)
        x=torch.cat([z,(x-.5)*2],1).contiguous(memory_format=torch.channels_last)
        x=self.body(x)
        return self.head(torch.cat([x.mean(2),x.amax(2)],1)).squeeze(1)


def train():
    import time
    start=time.monotonic()
    torch.manual_seed(7070)
    torch.set_num_threads(2)
    RUN.mkdir(exist_ok=True)
    x,y=build()
    x=torch.from_numpy(x).cuda()
    y=torch.from_numpy(y).long().cuda()
    model=Net().cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.025)
    epochs=14
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.002,epochs=epochs,steps_per_epoch=(len(x)+191)//192,pct_start=.15)
    print('data',x.shape,'time',time.monotonic()-start)
    for ep in range(1,epochs+1):
        stat=torch.zeros(3,device='cuda')
        for idx in torch.randperm(len(x),device='cuda').split(192):
            inp=x[idx]
            if torch.rand(())<.5:
                inp=inp.flip(1)
            if torch.rand(())<.20:
                inp[:,:,:,3:]=128
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                logits=model(inp)
                loss=nn.functional.cross_entropy(logits,y[idx],label_smoothing=.02)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
            opt.step()
            sch.step()
            err=(logits.detach().argmax(1)-y[idx]).abs()
            stat+=torch.stack([loss.detach()*len(idx),(err<=1).sum(),(err<=3).sum()])
        print(ep,'loss,within1,within3',np.round((stat/len(x)).cpu().numpy(),5),'sec',round(time.monotonic()-start,1))
        if ep in (6,14):
            torch.save(model.state_dict(),RUN/f'e{ep}.pt')


if __name__=='__main__':
    train()
