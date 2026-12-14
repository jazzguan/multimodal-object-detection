"""CP64: full RGB detector transfer + thermal/depth ConvNeXt at half scale."""
import json,sys
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import convnext_tiny
from safetensors.torch import load_file
from cp22_data import ROOT,sha
from cp30_h2 import SEEDS,decode,predict

EXT=ROOT/'work/external'
RGB=EXT/'deimv2-l-coco/model.safetensors'
AUX=ROOT/'work/cascade-convnext-t-896-v1/convnext-t-cascade-coco.pth'
HASHES=['c0d0f45fa62b785126db5b40f5530866fecaab2d340cea812d2ba5f0f5646163',
        '8f07c40bd70aad8a496d9e3ac44a26236269a959847624112c13f22620dc98b8']


def base():
    sys.path[:0]=[str(EXT/'DEIMv2'),str(EXT/'deimv2-deps')]
    from engine.core import YAMLConfig
    cfg=YAMLConfig(str(EXT/'DEIMv2/configs/deimv2/deimv2_dinov3_l_coco.yml'),num_classes=12,remap_mscoco_category=False)
    for k,v in json.loads(RGB.with_name('config.json').read_text()).items():cfg.yaml_cfg[k].update(v)
    cfg.yaml_cfg['DINOv3STAs']['weights_path']=None
    cfg.yaml_cfg['eval_spatial_size']=None;cfg.yaml_cfg['DEIMTransformer']['eval_spatial_size']=None
    net,criterion=cfg.model,cfg.criterion
    assert sha(RGB)==HASHES[0]
    src=load_file(RGB);dest=net.state_dict();heads=0
    for key,w in dest.items():
        if key in ('decoder.up','decoder.reg_scale'):continue
        t=src[key]
        if t.shape==w.shape:dest[key]=t;continue
        assert ('score_head' in key or 'denoising_class_embed' in key) and t.size(0) in (80,81)
        for i,idx in enumerate(SEEDS):w[i]=t[list(idx)].float().mean(0)
        if len(w)==13:w[-1]=t[-1]
        heads+=1
    assert heads==11 and set(src)-set(dest)<={'decoder.anchors','decoder.valid_mask'}
    net.load_state_dict(dest,strict=True)
    print('Loaded DEIMv2-L public COCO detector including DINOv3 and 11 adapted class tensors',flush=True)
    return net,criterion


def sensor_key(key):
    i,rest=key.split('.',1);i=int(i)
    if i%2==0:return f'backbone.downsample_layers.{i//2}.'+rest
    for k,v in [('layer_scale','gamma'),('block.0.','depthwise_conv.'),('block.2.','norm.'),('block.3.','pointwise_conv1.'),('block.5.','pointwise_conv2.')]:rest=rest.replace(k,v)
    return f'backbone.stages.{i//2}.'+rest


class SensorEncoder(nn.Module):
    def __init__(self):
        super().__init__();assert sha(AUX)==HASHES[1]
        raw=torch.load(AUX,map_location='cpu',weights_only=True);raw=raw.get('state_dict',raw)
        self.stages=convnext_tiny(weights=None,stochastic_depth_prob=.04).features[:6]
        self.stages.load_state_dict({k:raw[sensor_key(k)].reshape_as(v) for k,v in self.stages.state_dict().items()},strict=True)
        self.norms=nn.ModuleList(nn.LayerNorm(c,eps=1e-6) for c in [96,192,384])
        self.norms.load_state_dict({k:raw['backbone.norm'+k] for k in self.norms.state_dict()},strict=True)
        self.stages[:2].requires_grad_(False)
        print('Loaded ConvNeXt-T public COCO stem and stages 1-3',flush=True)

    def forward(self,x):
        features=[]
        for j,layer in enumerate(self.stages):
            x=layer(x)
            if j%2:features.append(self.norms[j//2](x.permute(0,2,3,1)).permute(0,3,1,2))
        return features


class CrossScale(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.rgb=nn.Conv2d(224,32,1);self.sensor=nn.Conv2d(c,96,1)
        self.gate=nn.Sequential(nn.Conv2d(128,32,1),nn.GroupNorm(8,32),nn.SiLU(),nn.Conv2d(32,1,1),nn.Sigmoid())
        self.residual=nn.Sequential(nn.GroupNorm(12,96),nn.SiLU(),nn.Conv2d(96,224,1,bias=False))
        nn.init.zeros_(self.residual[-1].weight)

    def forward(self,r,s):
        z=self.sensor(s);a=self.gate(torch.cat((self.rgb(r),z),1))
        return r+a*self.residual(z)

class Dual(nn.Module):
    def __init__(self,net):
        super().__init__();self.net=net;self.aux=SensorEncoder()
        self.fuse=nn.ModuleList(CrossScale(c) for c in (96,192,384))
        self.register_buffer('mean',torch.tensor([.485,.456,.406])[None,:,None,None]);self.register_buffer('std',torch.tensor([.229,.224,.225])[None,:,None,None])

    def forward(self,img,gt=None,strength=1.,rgb_only=False):
        x=img.permute(0,3,1,2).float()/255.;rgb=(x[:,:3]-self.mean)/self.std
        b=len(x);rand=lambda n:torch.rand((b,n,1,1),device=x.device)
        if self.training:
            rgb=rgb*(1+strength*((rand(1)-.5)*.48+(rand(3)-.5)*.18))+strength*((rand(1)-.5)*.7+(rand(3)-.5)*.2)
            rgb=rgb*(rand(1)>.045*strength)
        features=self.net.backbone(rgb.contiguous(memory_format=torch.channels_last))
        if not rgb_only:
            t=F.avg_pool2d(x[:,3:],2);ir=t[:,:1];dep=t[:,1:];valid=(dep>0).float()
            # Contrast-normalized thermal, robust relative depth and local thermal gradients.
            ir=(ir-ir.mean((2,3),keepdim=True))/(ir.std((2,3),keepdim=True)+.035)
            depth=torch.log1p(15*dep);cnt=valid.sum((2,3),keepdim=True).clamp_min(1.)
            depth=(depth-depth.sum((2,3),keepdim=True)/cnt)*valid
            depth=-depth/((depth.square().sum((2,3),keepdim=True)/cnt).sqrt()+.09)
            high=ir-F.avg_pool2d(ir,9,1,4,count_include_pad=False)
            if self.training:
                keep=rand(2)>.14*strength;ir=ir*keep[:,:1];high=high*keep[:,:1];depth=depth*keep[:,1:]
            aux=torch.cat([ir,.66*ir+.62*depth,.60*ir+.92*high-.28*depth],1).clamp(-3.,3.)
            sensor=self.aux(aux.contiguous(memory_format=torch.channels_last))
            features=[layer(v,s) for layer,v,s in zip(self.fuse,features,sensor,strict=True)]
        return self.net.decoder(self.net.encoder(features),gt)
