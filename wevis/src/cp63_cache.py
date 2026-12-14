"""CP63: frozen COCO ConvNeXt-L pyramid, no contest detector or proposal inputs."""
from pathlib import Path
import argparse, time, shutil
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import convnext_large
from cp22_data import BUILD, CACHE, ROOT, SPLIT, split, sha, dump
from cp45_panels import read

WEIGHTS=ROOT/'work/salience-convnextl-preflight/salience_detr_convnext_l_800_1333_coco_1x.pth'
DIGEST='b0d4322574e2272fa7f9341e76534fede41e18355a1f9826535f6359f9aea983'
DIR=BUILD/'cp63-pyramid-v1'
H,W=864,1536
LEVELS=[(H//s,W//s) for s in (8,16,32)]

def init():
    assert sha(WEIGHTS)==DIGEST
    raw=torch.load(WEIGHTS,map_location='cpu',weights_only=True)
    with torch.device('meta'):
        body=convnext_large(weights=None).features
        proj=nn.ModuleList(nn.Sequential(nn.Conv2d(c,256,1,bias=False),nn.GroupNorm(32,256)) for c in (384,768,1536))
    for obj,prefix in [(body,'backbone.features.'),(proj,'neck.convs.')]:
        obj.load_state_dict({k:raw[prefix+k] for k in obj.state_dict()},strict=True,assign=True)
        obj.requires_grad_(False).eval().to('cuda',memory_format=torch.channels_last)
    return body,proj

@torch.inference_mode()
def encode(body,proj,x):
    x=F.interpolate(x.permute(0,3,1,2).float()/255.,(H,W),mode='bilinear',align_corners=False,antialias=True)
    rgb=x[:,:3];rgb=(rgb-rgb.new_tensor([.485,.456,.406])[None,:,None,None])/rgb.new_tensor([.229,.224,.225])[None,:,None,None]
    aux=torch.cat((x[:,:3].mean(1,keepdim=True),x[:,3:],(x[:,4:5]>0).float()),1)
    out={'aux':(F.avg_pool2d(aux,2)*255).round().byte().contiguous()}
    with torch.autocast('cuda',dtype=torch.bfloat16):
        z=rgb.contiguous(memory_format=torch.channels_last)
        for i,m in enumerate(body):
            z=m(z)
            if i in (3,5,7):
                j=(i-3)//2;v=proj[j](z).float()
                assert tuple(v.shape[2:])==LEVELS[j]
                scale=v.abs().amax((2,3),keepdim=True).clamp_min(1e-5)/127
                out[f'p{j}']=(v/scale).round().clamp(-127,127).to(torch.int8).contiguous()
                out[f's{j}']=scale
    return {k:v.cpu() for k,v in out.items()}

def read_one(n):
    return torch.from_numpy(np.load(CACHE/(n+'.npy'),allow_pickle=False)).cuda(non_blocking=True)

def run(limit):
    torch.set_num_threads(3);meta,tr,va=split();start=time.time();DIR.mkdir(exist_ok=True)
    cfg=dict(weights=DIGEST,split=sha(SPLIT),size=[H,W],source=sha(__file__))
    if (DIR/'config.json').exists():assert read(DIR/'config.json')==cfg
    else:dump(DIR/'config.json',cfg)
    names=sorted(tr)+sorted(va);todo=[n for n in names if not (DIR/(n+'.pt')).exists()]
    initial=len(names)-len(todo)
    if not todo:
        dump(DIR/'complete.json',cfg);return
    if limit:todo=todo[:limit]
    assert shutil.disk_usage(DIR).free>len(todo)*8600000+8*10**9
    body,proj=init()
    for i,n in enumerate(todo,1):
        doc=encode(body,proj,read_one(n)[None]);record={k:v[0] for k,v in doc.items()}
        assert all(torch.isfinite(record[f's{j}']).all() for j in range(3))
        path=DIR/(n+'.pt');tmp=path.with_suffix('.tmp');torch.save(record,tmp);tmp.replace(path)
        if i==1 or i%40==0 or i==len(todo):
            s=dict(cached=initial+i,elapsed=round(time.time()-start,2),peak=round(torch.cuda.max_memory_allocated()/1048576),bytes=path.stat().st_size)
            print(s,flush=True);dump(DIR/'progress.json',s)
    if all((DIR/(n+'.pt')).exists() for n in names):dump(DIR/'complete.json',cfg)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--limit',type=int);run(a.parse_args().limit)
