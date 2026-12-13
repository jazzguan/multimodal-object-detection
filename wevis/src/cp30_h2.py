"""H2-DETR with a zero-initialized, gated IR/depth feature branch.

Upstream: Intellindust-AI-Lab/H2-DETR. We use the official COCO v1 weights.
This module contains only the WeVis adapter, loading and scoring code.
"""
from pathlib import Path
import sys, math
import torch
import torch.nn as nn
import numpy as np
from cp22_data import ROOT, sha

BASE=ROOT/'work/external/h2-official'
REPO=BASE/'H2-DETR-main'
HASHES={'l':'2eca23f0265606f85db788c4afb72b4e834da530b049373ba16373a355c6f4aa',
        'm':'6b04dd28c0e91bcff1a8295ce9ba01bc65900daa2a4a7205ee1a0a8567f017e5'}
# 0-indexed contiguous COCO80, only as initialization (train all heads).
SEEDS=((0,), (8,), (14,15,16,17,18,19,20,21,22,23), (13,56), (11,), (1,), (2,7,5), (32,), (9,), (58,45,39), (4,14), (1,3))


def load_pretrained(net,model):
    p=BASE/f'h2detr_{model}.pth'
    if sha(p)!=HASHES[model]:raise RuntimeError('Unexpected checkpoint hash: '+str(p))
    src=torch.load(p,map_location='cpu',weights_only=True)
    src=src.get('ema',src);src=src.get('module',src);src=src.get('model',src)
    target=net.state_dict()
    assert set(src)-set(target)<={'decoder.anchors','decoder.valid_mask'} and not set(target)-set(src)
    num=0
    for k,v in target.items():
        a=src[k]
        if v.shape==a.shape:target[k]=a;continue
        assert 'score_head' in k or 'denoising_class_embed' in k
        assert a.shape[0] in (80,81) and v.shape[0]==a.shape[0]-68 and a.shape[1:]==v.shape[1:]
        for i,indices in enumerate(SEEDS):
            v[i].copy_(a[list(indices)].float().mean(0))
        if len(v)==13:v[-1].copy_(a[-1])
        num+=1
    assert num==11
    net.load_state_dict(target,strict=True)


def create(model='l',pretrain=True,queries=300,dn=100):
    sys.path.insert(0,str(REPO))
    from engine.core import YAMLConfig
    cfg=YAMLConfig(str(REPO/f'configs/h2detr/h2detr_{model}.yml'),num_classes=12,remap_mscoco_category=False)
    cfg.yaml_cfg['eval_spatial_size']=None
    cfg.yaml_cfg['HierarchicalHybridViTAdapter']['skip_load_backbone']=True
    cfg.yaml_cfg['H2DETRTransformer'].update(num_queries=queries,num_denoising=dn)
    cfg.yaml_cfg['H2DETRCriterion']['matcher']['lap_backend']='scipy'
    net,loss=cfg.model,cfg.criterion
    if pretrain:load_pretrained(net,model)
    return net,loss


def block(a,b,stride=1):
    return nn.Sequential(nn.Conv2d(a,b,3,stride,1,bias=False),nn.BatchNorm2d(b),nn.SiLU())


class Sensor(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem=nn.Sequential(block(3,24,2),block(24,40,2),block(40,64,2),block(64,64))
        self.down=nn.ModuleList([block(64,80,2),block(80,96,2)])
        self.proj=nn.ModuleList([nn.Conv2d(k,256,1,bias=False) for k in (64,80,96)])
        self.gate=nn.ModuleList([nn.Sequential(nn.Conv2d(k+256,1,1),nn.Sigmoid()) for k in (64,80,96)])
        for m in self.proj:nn.init.zeros_(m.weight)

    def forward(self,x,backbone):
        y=self.stem(x);result=[]
        for i,(feat,proj,gate) in enumerate(zip(backbone,self.proj,self.gate)):
            if i:y=self.down[i-1](y)
            result.append(feat+gate(torch.cat([feat,y],1))*proj(y))
        return result


class Hybrid(nn.Module):
    def __init__(self,net,tri=True):
        super().__init__()
        self.net=net;self.sensor=Sensor() if tri else None
        self.register_buffer('m',torch.tensor([.485,.456,.406,.44,.35])[None,:,None,None])
        self.register_buffer('s',torch.tensor([.229,.224,.225,.26,.32])[None,:,None,None])

    def forward(self,img,gt=None,strength=1.):
        x=img.permute(0,3,1,2).float()/255.
        valid=(x[:,4:5]>0).float()
        x=(x-self.m)/self.s
        if self.training and strength:
            def rand(n):return torch.rand((len(x),n,1,1),device=x.device)
            x=x*(1+strength*(.5*(rand(1)-.5)+.20*(rand(5)-.5)))+strength*(.8*(rand(1)-.5)+.28*(rand(5)-.5))
            mask=(rand(2)>.16).float();x[:,3:]*=mask;valid*=mask[:,1:]
        rgb=x[:,:3].contiguous(memory_format=torch.channels_last)
        feat=self.net.backbone(rgb)
        if self.sensor is not None:
            extra=torch.cat((x[:,3:],valid),1).contiguous(memory_format=torch.channels_last)
            feat=self.sensor(extra,feat)
        return self.net.decoder(self.net.encoder(feat),gt)


def decode(output,flip=False,cut=.002,top=100):
    score=output['pred_logits'].float().sigmoid()
    box=output['pred_boxes'].float()
    lo=(box[:,:,:2]-box[:,:,2:]*.5).clamp(0,1)
    hi=(box[:,:,:2]+box[:,:,2:]*.5).clamp(0,1)
    mid=(hi+lo)*.5
    if flip:mid[:,:,0]=1-mid[:,:,0]
    batch=score.shape[0];v,i=score.flatten(1).topk(top,dim=1)
    coords=torch.cat([mid,hi-lo],2).gather(1,(i//12).unsqueeze(-1).expand(-1,-1,4))
    arr=torch.cat([(i%12).unsqueeze(-1),coords,v.unsqueeze(-1)],2).cpu().numpy()
    return [a[(a[:,5]>=cut)&(a[:,3:5]>1e-6).all(1)].tolist() for a in arr]


@torch.inference_mode()
def predict(model,batches,flip=False,cut=.002,top=100):
    model.eval();p={}
    for names,x,_ in batches:
        with torch.autocast('cuda',dtype=torch.bfloat16):z=model(x)
        p.update(zip(names,decode(z,flip,cut,top)))
    return p
