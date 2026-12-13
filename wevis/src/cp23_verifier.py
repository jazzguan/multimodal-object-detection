"""Independent crop verifier for frozen WeVis detections using DEIMv2's COCO initializer."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file
from cp22_data import ROOT, sha
from cp22_refiner import Samples, center, corners, paired_iou, block

PRETRAINED = ROOT/'work/external/deimv2-l-coco/model.safetensors'
PRETRAINED_SHA = 'c0d0f45fa62b785126db5b40f5530866fecaab2d340cea812d2ba5f0f5646163'


def load_encoder(source):
    # Import only the vendored ViT module. No upstream manager, network or training code needed.
    sys.path.insert(0,str(ROOT/'work/external/DEIMv2/engine/backbone'))
    from dinov3 import DinoVisionTransformer
    if sha(source)!=PRETRAINED_SHA: raise ValueError('Unexpected DEIMv2-L COCO file')
    encoder=DinoVisionTransformer(name='dinov3_vits16')
    state={k.removeprefix('backbone.dinov3.'):v for k,v in load_file(str(source)).items() if k.startswith('backbone.dinov3.')}
    encoder.load_state_dict(state,strict=True)
    print('Loaded',len(state),'DINOv3 tensors from DEIMv2-L COCO',flush=True)
    return encoder.eval().requires_grad_(False)


class Verifier(nn.Module):
    def __init__(self,source=PRETRAINED):
        super().__init__()
        self.encoder=load_encoder(source)
        self.reduce=nn.Sequential(nn.Dropout2d(.10),block(1152,192,1))
        self.out=nn.Sequential(block(192,96),nn.AdaptiveAvgPool2d(3),nn.Flatten())
        self.head=nn.Sequential(nn.Linear(3*3*96+2*192,384),nn.LayerNorm(384),nn.SiLU(),nn.Dropout(.24),nn.Linear(384,14))
        self.register_buffer('mean',torch.tensor([.485,.456,.406])[None,:,None,None])
        self.register_buffer('std',torch.tensor([.229,.224,.225])[None,:,None,None])

    def train(self,mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    def forward(self,raw):
        with torch.no_grad():
            x=raw[:,:,:,:3].float().permute(0,3,1,2)/255.
            x=(x-self.mean)/self.std
            if self.training:
                rand=lambda:torch.rand((len(x),3,1,1),device=x.device)
                x=x*(.88+.24*rand())+(rand()-.5)*.3
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=x.is_cuda):
                tokens=self.encoder.get_intermediate_layers(x.contiguous(),n=[5,8,11],reshape=True)
                tokens=torch.cat(tokens,dim=1).float()
        z=self.reduce(tokens)
        a=z.shape[-1]//4
        local=z[:,:,a:-a,a:-a]
        return self.head(torch.cat([self.out(z),local.mean((2,3)),local.amax((2,3))],1))


class VerifierSamples(Samples):
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        self.gts=[]
        for k in self.keys:
            a=np.array(self.meta[k]['labels']).reshape(-1,5)
            self.gts.append((a[:,0].astype(int),corners(a[:,1:5])))

    def examples(self,ids,seed,augment=True):
        rng=np.random.default_rng(seed)
        rows,_,gt=self.perturb(ids,rng,sigma=1.16)
        negatives=rng.random(len(ids))<.26
        n=negatives.sum()
        # Distractors include adjacent instances. Reassign each proposal to its best GT.
        wh=rows[negatives,4:6]
        s=rows[negatives,2:4]+rng.choice([-1.,1.],size=(n,2))*rng.uniform(.20,1.5,size=(n,2))*wh
        wh=np.minimum(.96,wh*np.exp(rng.normal(0,.22,(n,2))))
        rows[negatives,2:4]=np.clip(s,wh/2,1-wh/2)
        rows[negatives,4:6]=wh
        iou=paired_iou(corners(rows[:,2:6]),gt)
        for j in np.where(negatives|(iou<.5))[0]:
            cls,boxes=self.gts[int(rows[j,0])]
            scores=paired_iou(corners(rows[j,2:6]),boxes)
            k=scores.argmax()
            iou[j]=scores[k]
            rows[j,1]=cls[k]
        labels=np.where(iou>=.45,rows[:,1],12).astype(np.int64)
        images=self.render(rows)
        if augment:
            flip=rng.random(len(ids))<.5
            images[flip]=images[flip,:,::-1]
        return images,labels,iou.astype(np.float32)
