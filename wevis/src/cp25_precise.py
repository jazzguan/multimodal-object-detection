"""Fine localization: frozen DINOv3, RGB edges, infrared and depth fusion."""
from __future__ import annotations
import torch
import numpy as np
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18, ResNet18_Weights
from cp22_refiner import Samples, corners, center, block
from cp23_verifier import load_encoder, PRETRAINED


class PreciseSamples(Samples):
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        self.sizes=np.array([self.meta[n]['size'] for n in self.keys])

    def perturb(self,ids,rng,*,sigma=1.):
        b=self.targets[ids].copy()
        g=corners(b[:,2:6]);wh=b[:,4:6]
        px=(wh*self.sizes[b[:,0].astype(int)]).clip(2)
        # Some errors are shared translations, others affect only one side.
        level=rng.choice([.35,.75,1.,1.75,2.7],size=(len(b),1),p=[.12,.23,.32,.22,.11])
        sd=np.clip((.023+1.7/px)*level*sigma,.006,.155)
        common=rng.normal(size=wh.shape); sides=rng.normal(size=g.shape)
        delta=np.tile(sd,(1,2))*(.50*np.tile(common,(1,2))+.866*sides)
        trial=(g+np.clip(delta,-.22,.22)*np.tile(wh,(1,2))).clip(0,1)
        b[:,2:6]=center(trial)
        target=(g-trial)/np.tile(b[:,4:6],(1,2))
        return b,target,g


class Precise(nn.Module):
    def __init__(self,side=192,pretrained=True,sensors=True):
        super().__init__()
        if side%32 or not sensors:raise ValueError('CP25 expects aligned RGB, IR and D')
        self.side=side
        rn=resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        self.body=nn.ModuleList([nn.Sequential(rn.conv1,rn.bn1,rn.relu,rn.maxpool,rn.layer1),rn.layer2])
        self.encoder=load_encoder(PRETRAINED)
        self.reduce=nn.Sequential(nn.Dropout2d(.08),block(1152,96,1),block(96,64))
        self.mid=block(128,32,1)
        self.aux=nn.Sequential(block(5,32,5,2),block(32,32,3,2),block(32,32))
        self.cls=nn.Embedding(12,12)
        self.fuse=nn.Sequential(block(64+64+32+32+12+2,128,1),block(128,96),block(96,64))
        self.edge=nn.Sequential(block(64,64),nn.Conv2d(64,8*4,1),nn.PixelShuffle(2))
        self.quality=nn.Sequential(block(64,32),nn.AdaptiveAvgPool2d(4),nn.Flatten(),nn.Linear(512,128),nn.SiLU(),nn.Linear(128,1))
        self.register_buffer('mean',torch.tensor([.485,.456,.406,.42,.40])[None,:,None,None])
        self.register_buffer('std',torch.tensor([.229,.224,.225,.25,.32])[None,:,None,None])
        grid=(torch.arange(side//4)+.5)/(side//4)*2-1
        self.register_buffer('xy',torch.stack(torch.meshgrid(grid,grid,indexing='xy'))[None])
        self.register_buffer('bins',(torch.arange(side//4)+.5)/(side//4)-.5)

    def train(self,mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    @staticmethod
    def vote(edge,weight):
        # Robust, content-dependent integration along the side. Keep part uniform.
        return .75*(edge*weight.softmax(-2)).sum(-2)+.25*edge.mean(-2)

    def forward(self,raw,cls,augment=False):
        x=(raw.permute(0,3,1,2).float()/255.-self.mean)/self.std
        if augment:
            rnd=lambda c:torch.rand((len(x),c,1,1),device=x.device)
            x=x*(.85+.30*rnd(5))+(rnd(5)-.5)*.35
            x[:,3:]*=rnd(2)>.18
        rgb=x[:,:3]
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16,enabled=rgb.is_cuda):
            layers=self.encoder.get_intermediate_layers(rgb.contiguous(),n=[5,8,11],reshape=True)
        a=self.body[0](rgb)
        up=lambda y:F.interpolate(y,size=a.shape[-2:],mode='bilinear',align_corners=False)
        cl=self.cls(cls)[:,:,None,None].expand(-1,-1,*a.shape[-2:])
        z=self.fuse(torch.cat([a,up(self.mid(self.body[1](a))),up(self.reduce(torch.cat(layers,1).float())),
                               self.aux(x),cl,self.xy.expand(len(a),-1,-1,-1)],1))
        h=self.side//4
        e=self.edge(z).float(); focus=slice(h//2,3*h//2)
        lr=e[:,[0,2,4,6],focus,:]
        tb=e[:,[1,3,5,7],:,focus].transpose(-1,-2)
        hz=self.vote(*lr.chunk(2,1)); vt=self.vote(*tb.chunk(2,1))
        logits=torch.stack([hz[:,0,:h],vt[:,0,:h],hz[:,1,h:],vt[:,1,h:]],1)
        p=logits.softmax(-1); offset=(p*self.bins).sum(-1)
        spread=(p*(self.bins-offset[:,:,None]).abs()).sum(-1)
        return offset,logits,self.quality(z).float().sigmoid().flatten(),spread
