"""CP46: high-detail triplanar crops and dense distributional boundary localization.
The anchor is an object proposal; training never sees its exact coordinates as a feature.
The network predicts absolute endpoints in a randomized window, not a synthetic jitter residual.
"""
from __future__ import annotations
import numpy as np, cv2, json, torch
from torch import nn
from torch.nn import functional as F
from concurrent.futures import ThreadPoolExecutor
from cp22_data import CACHE, BUILD, SPLIT, sha, dump, split, read_image, ROOT
from cp25_geometry import center, corners
from torchvision.models import resnet18,ResNet18_Weights


def read(path):return json.loads(path.read_text(encoding='utf8'))


def annotations():
    result={}
    for part in ('fit','holdout'):
        doc=read(CACHE/(part+'.json'));assert doc['split_sha256']==sha(SPLIT)
        result.update(doc['images'])
    assert len(result)==2000
    return result


def context_box(p,z=1.65):
    wh=p[...,2:4];geom=np.sqrt(wh[...,0:1]*wh[...,1:2])
    # Blend towards square, retaining the long dimension of very thin objects.
    return np.concatenate((p[...,:2],(wh*.93+geom*.07)*z),axis=-1)


def render(im,box,side):
    x,y,w,h=box;sx=w/side;sy=h/side
    m=np.array([[sx,0,x-.5-sx*(side-1)*.5],[0,sy,y-.5-sy*(side-1)*.5]],np.float32)
    return cv2.warpAffine(im,m,(side,side),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)


class Sampler:
    def __init__(self,side,fold=0,threads=4):
        meta=annotations();self.map=meta
        self.names=sorted(meta) if fold<0 else sorted(split(fold)[1]);self.side=side
        self.files={};objs=[];self.work=ThreadPoolExecutor(threads)
        for i,n in enumerate(self.names):
            r=meta[n];size=np.tile(r['size'],2)
            for b in sorted(set(map(tuple,r['labels']))):
                if min(np.array(b[3:])*size[:2])>=3:objs.append([i,b[0],*(np.asarray(b[1:])*size)])
        self.rows=np.asarray(objs,float);self.classes=self.rows[:,1].astype(int)
        self.prob=np.bincount(self.classes)[self.classes].astype(float)**(-.48);self.prob/=self.prob.sum()

    def image(self,i):
        if i not in self.files:self.files[i]=np.load(CACHE/(self.names[i]+'.npy'),mmap_mode='r')
        return self.files[i]

    def schedule(self,rng,extra):
        ids=np.r_[np.arange(len(self.rows)),rng.choice(len(self.rows),extra,p=self.prob)];rng.shuffle(ids);return ids

    def batch(self,ids,seed):
        rng=np.random.default_rng(seed);r=self.rows[ids];g=r[:,2:6];wh=g[:,2:];n=len(r)
        # Large unpredictable crop changes remove the fixed-centre target shortcut.
        z=np.exp(rng.uniform(np.log(1.36),np.log(2.18),(n,1)))
        window=context_box(g,z);window[:,2:]*=np.exp(rng.normal(0,.095,(n,2)))
        window[:,2:]=np.maximum(window[:,2:],1.20*wh)
        delta=rng.uniform(-1,1,(n,2))*np.minimum(.21*wh,.40*(window[:,2:]-wh))
        window[:,:2]+=delta
        # Subpixel crop origin / endpoints in [0,1] including the last pixel.
        tgt=.5+(corners(g)-np.tile(window[:,:2],2))/np.tile(window[:,2:],2)
        assert tgt.min()>0 and tgt.max()<1
        mirror=rng.random(n)<.5
        def one(i):
            a=render(self.image(int(r[i,0])),window[i],self.side)
            return a[:,::-1] if mirror[i] else a
        x=np.stack(list(self.work.map(one,range(n))))
        tgt[mirror,0],tgt[mirror,2]=1.-tgt[mirror,2].copy(),1.-tgt[mirror,0].copy()
        return x,r[:,1].astype('i8'),np.log(window[:,2:]/100.).astype('f'),tgt.astype('f')


def cb(a,b,k=3,stride=1):
    return nn.Sequential(nn.Conv2d(a,b,k,stride,k//2,bias=False),nn.BatchNorm2d(b),nn.SiLU())


class Detail(nn.Module):
    def __init__(self,side=160,pretrained=True):
        super().__init__();self.side=side
        backbone=resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        self.body=nn.ModuleList([nn.Sequential(backbone.conv1,backbone.bn1,backbone.relu,backbone.maxpool,backbone.layer1),backbone.layer2,backbone.layer3])
        # Keep a stride-2 path for thin targets; all three modalities are normalized locally as well as globally.
        self.skin=nn.Sequential(cb(10,32,5,2),cb(32,32))
        self.sense=nn.Sequential(cb(32,48,3,2),cb(48,48),cb(48,48))
        self.code=nn.Embedding(12,16)
        self.up3=cb(256,64,1);self.up2=cb(128,48,1)
        self.fusion=nn.Sequential(cb(64+48+64+48+16+4,128,1),cb(128,96),cb(96,64))
        self.decode=nn.Sequential(cb(64+32,48,1),cb(48,48),cb(48,32),nn.Conv2d(32,16,1))
        self.rois=nn.Sequential(cb(64,32,1),nn.AdaptiveAvgPool2d(4),nn.Flatten(),nn.Linear(512,128),nn.SiLU(),nn.Dropout(.15),nn.Linear(128,4))
        self.register_buffer('mean',torch.tensor([.485,.456,.406,.42,.40])[None,:,None,None]);self.register_buffer('std',torch.tensor([.229,.224,.225,.25,.32])[None,:,None,None])
        grid=(torch.arange(side//4)+.5)/(side//4)-.5
        self.register_buffer('xy',torch.stack(torch.meshgrid(grid,grid,indexing='xy'))[None]);self.register_buffer('bins',(torch.arange(side)+.5)/side)

    def forward(self,raw,cls,wh,aug=False):
        x=(raw.permute(0,3,1,2).float()/255.-self.mean)/self.std
        if aug:
            rnd=lambda k:torch.rand(len(x),k,1,1,device=x.device)
            x=x*(.78+.44*rnd(5))+.48*(rnd(5)-.5)
            x[:,3:]*=(rnd(2)>.22)
            x[:,:3]*=(rnd(1)>.015)
        sig,mu=torch.std_mean(x,dim=(2,3),keepdim=True,correction=0)
        skin=self.skin(torch.cat([x,((x-mu)/(sig+.13)).clamp(-4,4)],1));aux=self.sense(skin)
        a=self.body[0](x[:,:3]);b=self.body[1](a);c=self.body[2](b)
        def resize(y,z=a):return F.interpolate(y,z.shape[2:],mode='bilinear',align_corners=False)
        cues=torch.cat((self.code(cls),wh),1)[:,:,None,None].expand(-1,-1,*a.shape[2:])
        f=self.fusion(torch.cat([a,resize(self.up2(b)),resize(self.up3(c)),aux,cues,self.xy.expand(len(a),-1,-1,-1)],1))
        uncertainty=self.rois(f).float()
        h=self.decode(torch.cat([resize(f,skin),skin],1)).float()
        # Two phase channels per side retain single-pixel resolution in the output.
        def reduce(z):
            v,w=z.chunk(2,1);w=.82*w.softmax(2)+.18/w.size(2)
            return (v*w).sum(2).reshape(len(x),2,2,-1).transpose(2,3).flatten(2)
        lr=reduce(h[:,:8]);tb=reduce(h[:,8:].transpose(2,3))
        logits=torch.stack([lr[:,0],tb[:,0],lr[:,1],tb[:,1]],1)
        return logits,uncertainty

    def distribution(self,logits):
        p=logits.softmax(-1);b=self.bins
        mu=(p*b).sum(-1);err=(p*(b-mu[...,None]).abs()).sum(-1)
        # Downweight secondary modes instead of taking the argmax of a broad distribution.
        z=p/(1.+((b-mu[...,None])/(.018+1.5*err[...,None]))**2)
        return (z*b).sum(-1)/z.sum(-1).clamp_min(1.e-8),err

    def loss(self,logits,uncertainty,y):
        d=abs(y[:,:,None]-self.bins);t=(-(d*self.side/1.28)**2*.5).softmax(-1)
        ce=-(t*logits.log_softmax(-1)).sum(2)
        # Robust loss on all four absolute endpoints. Diffuse wrong labels should not dominate.
        crps=(logits.softmax(-1).cumsum(-1)-t.cumsum(-1)).square().mean(-1)
        pos,_=self.distribution(logits);res=abs(pos-y)
        logstd=uncertainty.clamp(-5,3)-3.5
        uq=res.detach()*torch.exp(-logstd)+logstd
        loss=ce.mean()+9.0*crps.mean()+3.*res.mean()+.08*uq.mean()
        return loss,res.detach().mean()
