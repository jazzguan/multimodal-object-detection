"""Class-conditioned, multimodal box refinement after WeVis fusion.

All normalized external rows are [class, cx, cy, w, h, confidence]. The network
sees the original pixels around a proposed box, never the detector scores or GT.
"""
from __future__ import annotations
import json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18, ResNet18_Weights
from cp22_data import CACHE, SPLIT, sha, split


def corners(xywh):
    mid,wh = xywh[..., :2],xywh[..., 2:4]
    return np.concatenate([mid-wh*.5,mid+wh*.5],axis=-1)


def center(xyxy):
    lo,hi = xyxy[..., :2],xyxy[..., 2:4]
    return np.concatenate([(lo+hi)*.5,hi-lo],axis=-1)


def paired_iou(a,b):
    inter=(np.minimum(a[...,2:],b[...,2:])-np.maximum(a[...,:2],b[...,:2])).clip(0).prod(-1)
    return inter/((a[...,2:]-a[...,:2]).prod(-1)+(b[...,2:]-b[...,:2]).prod(-1)-inter).clip(1e-10)


def crop(im, box, side):
    # Align pixel centres: box occupies the middle half of a 2x context window.
    h,w=im.shape[:2]
    cx,cy,bw,bh=box
    sx,sy=2*bw*w/side,2*bh*h/side
    m=np.array([[sx,0,(cx-bw)*w+.5*sx-.5],[0,sy,(cy-bh)*h+.5*sy-.5]],np.float64)
    return cv2.warpAffine(im,m,(side,side),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


def load_index(mode):
    obj=json.loads((CACHE/(mode+'.json')).read_text())
    _,train,val=split()
    if obj['split_sha256']!=sha(SPLIT) or set(obj['images'])!=set(train if mode=='fit' else val):
        raise ValueError('Rebuild cache to match split')
    return obj['images']


class Samples:
    def __init__(self, mode, side, workers=6, precision=False):
        self.precision=precision
        self.meta=load_index(mode)
        self.keys=list(self.meta)
        self.targets=[]
        for i,n in enumerate(self.keys):
            gt=self.meta[n]['labels']
            if mode=='fit':
                gt=sorted(set(map(tuple,gt)))
            for r in gt:
                self.targets.append([i,*r])
        self.targets=np.asarray(self.targets,dtype=np.float64)
        self.side=side
        self.images={}
        self.pool=ThreadPoolExecutor(max_workers=workers)

    def image(self,i):
        if i not in self.images:
            self.images[i]=np.load(CACHE/(self.keys[i]+'.npy'),mmap_mode='r',allow_pickle=False)
        return self.images[i]

    def render(self, rows):
        def chunk(part):
            return [crop(self.image(int(r[0])),r[2:6],self.side) for r in part]
        parts=[rows[i:i+12] for i in range(0,len(rows),12)]
        arrays=self.pool.map(chunk,parts)
        return np.stack([item for a in arrays for item in a])

    def perturb(self, ids, rng, *, sigma=1.):
        rows=self.targets[ids].copy()
        gt=corners(rows[:,2:6])
        scales=np.tile(rows[:,4:6],(1,2))
        # Independent side and common centre errors. No resampled GT crop is cached.
        if self.precision:
            s=rng.choice([0.,.024,.05,.10,.16],size=(len(ids),1),p=[.15,.32,.30,.15,.08])*sigma
        else:
            s=rng.choice([.028,.055,.09,.135],size=(len(ids),1),p=[.15,.3,.35,.2])*sigma
        d=.88*rng.normal(size=gt.shape)+.44*np.tile(rng.normal(size=(len(ids),2)),(1,2))
        noise=np.clip(s*d,-.235,.235)
        p=np.clip(gt+noise*scales,0.,1.)
        rows[:,2:6]=center(p)
        target=(gt-p)/np.tile(rows[:,4:6],(1,2))
        return rows,target,gt

    def augmented(self,ids,seed):
        rng=np.random.default_rng(seed)
        rows,targets,_=self.perturb(ids,rng)
        images=self.render(rows)
        flip=rng.random(len(ids))<.5
        images[flip]=images[flip,:,::-1]
        targets[flip]=targets[flip][:,[2,1,0,3]]*[-1,1,-1,1]
        return images,rows[:,1].astype(np.int64),targets.astype(np.float32)


def block(cin,cout,k=3,stride=1):
    return nn.Sequential(nn.Conv2d(cin,cout,k,stride,k//2,bias=False),nn.BatchNorm2d(cout),nn.SiLU())


class Boundary(nn.Module):
    def __init__(self, side=128, pretrained=True, sensors=True):
        super().__init__()
        if side%32: raise ValueError('Choose a multiple of 32')
        self.side=side
        self.sensors=sensors
        rn=resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        self.body=nn.ModuleList([nn.Sequential(rn.conv1,rn.bn1,rn.relu,rn.maxpool,rn.layer1),rn.layer2,rn.layer3])
        self.aux=nn.Sequential(block(5 if sensors else 3,32,5,2),block(32,32,3,2),block(32,32))
        self.sem=block(256,48,1)
        self.mid=block(128,32,1)
        self.cls=nn.Embedding(12,12)
        self.mix=nn.Sequential(block(64+32+48+32+12+2,96,1), block(96,64),block(64,64))
        self.edges=nn.Sequential(nn.Conv2d(64,4*4,1),nn.PixelShuffle(2))
        self.quality=nn.Sequential(block(64,32),nn.AdaptiveAvgPool2d(4),nn.Flatten(),
                                   nn.Linear(512,128),nn.SiLU(),nn.Linear(128,1))
        self.register_buffer('mean',torch.tensor([.485,.456,.406,.42,.40])[None,:,None,None])
        self.register_buffer('std',torch.tensor([.229,.224,.225,.25,.32])[None,:,None,None])
        grid=(torch.arange(side//4)+.5)/(side//4)*2-1
        self.register_buffer('xy', torch.stack(torch.meshgrid(grid,grid,indexing='xy'))[None])
        self.register_buffer('bins',(torch.arange(side//4)+.5)/(side//4)-.5)

    def forward(self, raw, cls, augment=False):
        x=raw.permute(0,3,1,2).float()/255.
        x=(x-self.mean)/self.std
        if augment:
            rnd=lambda c: torch.rand((len(x),c,1,1),device=x.device)
            x=x*(.80+.4*rnd(5))+(rnd(5)-.5)*.42
            keep=rnd(2)>.18
            x[:,3:]*=keep
            x[:,:3]*=(rnd(1)>.025) | ~keep.any(1,keepdim=True)
        a=self.body[0](x[:,:3])
        b=self.body[1](a)
        c=self.body[2](b)
        up=lambda t:F.interpolate(t,size=a.shape[-2:],mode='bilinear',align_corners=False)
        cl=self.cls(cls)[:,:,None,None].expand(-1,-1,*a.shape[-2:])
        z=self.mix(torch.cat([a,up(self.mid(b)),up(self.sem(c)),self.aux(x if self.sensors else x[:,:3]),
                              cl,self.xy.expand(len(x),-1,-1,-1)],dim=1))
        # Each side votes along its own axis. The search covers half the context window.
        e=self.edges(z).float()
        h=self.side//4
        horiz=e[:,[0,2],h//2:3*h//2,:].mean(2)
        vert=e[:,[1,3],:,h//2:3*h//2].mean(3)
        logits=torch.stack([horiz[:,0,:h],vert[:,0,:h],horiz[:,1,h:],vert[:,1,h:]],1)
        prob=logits.softmax(dim=-1)
        offset=(prob*self.bins).sum(-1)
        dev=(prob*(self.bins-offset[...,None]).abs()).sum(-1)
        return offset,logits,self.quality(z).float().sigmoid().flatten(),dev


def loss_fn(net, result, target):
    off,logits,quality,dev=result
    t=((target+.5)*len(net.bins)-.5).clamp(0,len(net.bins)-1.001)
    lo=t.long()
    p=logits.log_softmax(-1)
    ce=-(p.gather(-1,lo[...,None]).squeeze(-1)*(lo+1-t)+p.gather(-1,(lo+1)[...,None]).squeeze(-1)*(t-lo))
    coord=F.smooth_l1_loss(off,target,beta=.015,reduction='none')
    gain=((target[:,2:]+1).minimum(torch.ones_like(target[:,2:]))-target[:,:2].clamp_min(0)).clamp_min(0).prod(1)
    iou=gain/(1+(1+target[:,2:]-target[:,:2]).prod(1)-gain)
    qloss=F.smooth_l1_loss(quality,iou,beta=.05)
    # Limit the influence of badly clipped proposals and ambiguous edge labels.
    weight=(iou/.50).clamp(.2,1)[:,None]
    return ((ce+6*coord)*weight).mean()+1.5*qloss
