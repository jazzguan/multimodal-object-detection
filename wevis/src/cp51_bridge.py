"""CP51: fuse the three WeVisOne features into the H2-DETR pyramid before query selection."""
from __future__ import annotations
import json,math,cv2,numpy as np,torch
from torch import nn
from torch.nn import functional as F
from cp51_compact import D,BUILD,SPLIT,split,sha
from cp22_data import CACHE,ROOT,read_image
from cp30_h2 import create,Hybrid,decode
from cp45_panels import H2,read
from cp25_geometry import corners,center


def block(a,b,k=1):
    return nn.Sequential(nn.Conv2d(a,b,k,padding=k//2,bias=False),nn.GroupNorm(8,b),nn.SiLU())


class Inject(nn.Module):
    def __init__(self):
        super().__init__()
        self.rgb=block(384,96);self.ir=block(384,48);self.dep=block(384,48)
        self.trunk=nn.Sequential(block(192,128),block(128,96,3))
        self.adapters=nn.ModuleList([nn.Sequential(block(96,80),nn.Conv2d(80,256,1,bias=False)) for i in range(3)])
        self.gates=nn.ModuleList([nn.Sequential(nn.Conv2d(256,32,1),nn.Sigmoid(),nn.Conv2d(32,1,1),nn.Sigmoid()) for i in range(3)])
        for a in self.adapters:nn.init.zeros_(a[-1].weight)

    def forward(self,x,v):
        a,b,c=v;r=self.rgb(a);i=self.ir(b);d=self.dep(c)
        if self.training:
            drop=lambda y,p:y*(torch.rand(len(y),1,1,1,device=y.device)>p)
            i=drop(i,.18);d=drop(d,.18);r=drop(r,.06)
        resize=lambda z,hw:F.interpolate(z,size=hw,mode='bilinear',align_corners=False)
        z=self.trunk(torch.cat([r,resize(i,r.shape[-2:]),resize(d,r.shape[-2:])],1));z=F.dropout2d(z,.15,self.training)
        return [(f+resize(m(z),f.shape[-2:])*g(f)).to(f.dtype) for f,m,g in zip(x,self.adapters,self.gates,strict=True)]


class Joint(nn.Module):
    def __init__(self,detector):
        super().__init__();self.base=detector.requires_grad_(False).eval();self.bridge=Inject()

    def train(self,mode=True):
        super().train(mode);self.base.eval()
        # Only the decoder's training outputs/denoising are needed for the losses.
        self.base.net.decoder.train(mode)
        for m in self.base.net.decoder.modules():
            if isinstance(m,nn.modules.batchnorm._BatchNorm):m.eval()
        return self

    def forward(self,img,v,gt=None):
        with torch.no_grad():
            x=img.permute(0,3,1,2).float()/255.;valid=(x[:,4:5]>0).float();x=(x-self.base.m)/self.base.s
            rgb=x[:,:3].contiguous(memory_format=torch.channels_last)
            feat=self.base.net.backbone(rgb);aux=torch.cat([x[:,3:],valid],1).contiguous(memory_format=torch.channels_last)
            feat=self.base.sensor(aux,feat)
            feat=self.base.net.encoder(feat)
        z=self.bridge(feat,v)
        return self.base.net.decoder(z,gt)


def make(epoch=19):
    source=H2/f'e{epoch}.pt';s=torch.load(source,map_location='cpu',weights_only=True);cfg=s['config']
    assert cfg['fold']==0 and cfg['split_sha']==sha(SPLIT) and s['epoch']==epoch and not cfg['rgb']
    backbone,criterion=create('l',pretrain=False,queries=cfg['queries'],dn=cfg['dn']);base=Hybrid(backbone,True);base.load_state_dict(s['net'])
    return Joint(base).to(device='cuda',memory_format=torch.channels_last),criterion.cuda()


class Samples:
    def __init__(self,full=False,test=False):
        from concurrent.futures import ThreadPoolExecutor
        self.test=test;self.pool=ThreadPoolExecutor(4);meta,tr,va=split()
        self.tr=sorted(meta if full else tr);self.va=[] if full else sorted(va);self.root=D/('all' if full else 'fold0')/('test' if test else 'train')
        if test:
            assert full
            self.files={p.stem:p.name for p in (ROOT/'data/Test1000/visible').iterdir() if p.suffix.lower() in ['.jpg','.png','.jpeg']}
            assert len(self.files)==1000;self.va=sorted(self.files);self.tr=[];return
        z=read(CACHE/'fit.json')['images'];z.update(read(CACHE/'holdout.json')['images']);self.gt={n:np.asarray(r['labels'],float).reshape(-1,5) for n,r in z.items()}
        self.labels={n:np.unique(self.gt[n],axis=0) for n in self.tr}

    def one(self,spec):
        n,flip,seed,w,h=spec;v=np.load(self.root/('mirror' if flip else 'normal')/(n+'.npy'),allow_pickle=False)
        if not self.test:im=np.load(CACHE/(n+'.npy'),mmap_mode='r',allow_pickle=False)
        else:im=read_image(ROOT/'data/Test1000',self.files[n])
        ih,iw=im.shape[:2];assert v.shape==((1168 if iw==1920 else 508),384)
        planes=[v[:-288].reshape((22,40,384) if iw==1920 else (11,20,384)),v[-288:-144].reshape(9,16,384),v[-144:].reshape(9,16,384)]
        # Crop RGB/IR/depth and precomputed tokens with the same spatial transform.
        rect=(0.,0.,1.,1.);y=None
        if seed is not None:
            rng=np.random.default_rng(seed);y=self.labels[n].copy()
            if len(y) and rng.random()<.45:
                fac=rng.uniform(.65,.98);sw=round(fac*iw);sh=round(fac*ih)
                px,py=y[rng.integers(len(y)),1:3]*[iw,ih]
                l=int(np.clip(px-rng.uniform(.05,.95)*sw,0,iw-sw));t=int(np.clip(py-rng.uniform(.05,.95)*sh,0,ih-sh))
                box=(corners(y[:,1:])*[iw,ih,iw,ih]-[l,t,l,t])/[sw,sh,sw,sh];b=center(box.clip(0,1));take=(b[:,2:]*[w,h]>=2).all(1)
                if take.any():
                    y=y[take];y[:,1:]=b[take];im=im[t:t+sh,l:l+sw];rect=((iw-l-sw if flip else l)/iw,t/ih,sw/iw,sh/ih)
            if flip:y[:,1]=1-y[:,1]
        x=cv2.resize(im,(w,h),interpolation=cv2.INTER_LINEAR)
        if flip:x=x[:,::-1].copy()
        return x,planes,y,rect

    def batches(self,ids,batch,seed=None,flip=False,w=1152,h=704):
        rng=np.random.default_rng(seed)
        def submit(i):return [self.pool.submit(self.one,(n,bool(rng.integers(2)) if seed is not None else flip,None if seed is None else rng.integers(2**31),w,h)) for n in ids[i:i+batch]]
        current=submit(0)
        for j in range(0,len(ids),batch):
            records=current;current=submit(j+batch);pix,fts,labels,rect=zip(*(f.result() for f in records),strict=True)
            x=torch.as_tensor(np.stack(pix),device='cuda');regions=torch.tensor(rect,dtype=torch.float32,device='cuda');outs=[]
            for a,hw in enumerate(((22,40),(9,16),(9,16))):
                # Pad low-res token maps by repetition, then interpolate to the common grid.
                z=[f[a] for f in fts];v=np.stack([item if item.shape[:2]==hw else item.repeat(2,0).repeat(2,1) for item in z])
                v=torch.as_tensor(v,device='cuda',dtype=torch.float32).permute(0,3,1,2)
                if seed is not None:
                    gu=(torch.arange(hw[1],device='cuda')+.5)/hw[1];gv=(torch.arange(hw[0],device='cuda')+.5)/hw[0]
                    grid=torch.stack(torch.meshgrid(gu,gv,indexing='xy'),-1)[None]*regions[:,None,None,2:]+regions[:,None,None,:2]
                    v=F.grid_sample(v,2*grid-1,padding_mode='border',align_corners=False)
                outs.append(v)
            targets=None if seed is None else [dict(labels=torch.as_tensor(g[:,0],device='cuda',dtype=torch.long),boxes=torch.as_tensor(g[:,1:],device='cuda',dtype=torch.float32)) for g in labels]
            yield ids[j:j+batch],x,outs,targets
