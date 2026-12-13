"""DINOv3 center / contour / context features for true fused proposals.
Model fitting is separate. Extractor does not read labels of any kind.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn import functional as F
from cp22_data import BUILD, CACHE, ROOT, read_image, sha
from cp22_refiner import crop
from cp23_verifier import PRETRAINED, PRETRAINED_SHA, load_encoder
from cp22_predict import read_predictions

OUT=BUILD/'cp28-vectors'


@torch.inference_mode()
def encode(model,pixels,mirror=True):
    x=torch.as_tensor(pixels,device='cuda').permute(0,3,1,2).float()/255.
    x=(x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
    if mirror:x=torch.cat([x,x.flip(-1)])
    with torch.autocast('cuda',dtype=torch.bfloat16):
        tokens=model.get_intermediate_layers(x.contiguous(),n=[5,8,11],reshape=True)
    parts=[]
    for z in tokens:
        z=z.float();k=z.shape[-1]//4
        if mirror:
            u,v=z.chunk(2);z=(u+v.flip(-1))*.5
        def avg(cut):return z[:,:,cut:-cut,cut:-cut].mean((2,3))
        mid=avg(k);inner=avg(k+1);outer=avg(k-1)
        parts.extend([mid,inner-outer,z.mean((2,3))])
    vec=torch.stack(parts,1)
    return F.normalize(vec,dim=2).half().cpu().numpy()


def load_group(tag):
    if tag=='test':
        from zipfile import ZipFile
        from cp20_area_package import parse
        src=BUILD.parent/'47/results.zip'
        with ZipFile(src) as z: p=parse(z)
        assert len(p)==1000
    else:
        src=BUILD/'fold0'/(tag+'.json');p=read_predictions(src)
    return src,p


def run(tag,model,side,batch):
    src,p=load_group(tag);OUT.mkdir(exist_ok=True)
    dest=OUT/f'{tag}-{side}.npz'
    if dest.exists():
        z=np.load(dest,allow_pickle=False)
        if str(z['inputs'])!=sha(src) or str(z['encoder'])!=PRETRAINED_SHA:raise ValueError(dest)
        print('reusing',dest,flush=True);return
    start=time.time();names=sorted(p);vectors=[]
    if tag=='test':
        root=ROOT/'data/Test1000'
        reader={q.stem:q.name for q in (root/'visible').iterdir() if q.suffix.lower() in ['.jpg','.jpeg','.png']}
        assert sorted(reader)==names
    def render(n):
        if not p[n]:return []
        im=read_image(root,reader[n]) if tag=='test' else np.load(CACHE/(n+'.npy'),mmap_mode='r',allow_pickle=False)
        rgb=np.ascontiguousarray(im[:,:,:3])
        return [crop(rgb,r[1:5],side) for r in p[n]]
    with ThreadPoolExecutor(max_workers=4) as pool:
        queue=[]
        for j in range(0,len(names),32):
            for patches in pool.map(render,names[j:j+32]):
                queue.extend(patches)
                while len(queue)>=batch:
                    vectors.append(encode(model,np.stack(queue[:batch])));del queue[:batch]
            if j%128==0:print(tag,j,len(names),round(time.time()-start,2),flush=True)
        if queue:vectors.append(encode(model,np.stack(queue)))
    x=np.vstack(vectors);assert np.isfinite(x).all() and x.shape==(sum(map(len,p.values())),9,384)
    tmp=dest.with_suffix('.tmp.npz')
    np.savez(tmp,x=x,inputs=sha(src),encoder=PRETRAINED_SHA,names=np.asarray(names),counts=np.asarray([len(p[n]) for n in names]))
    tmp.replace(dest)
    print(tag,'done',x.shape,round(time.time()-start,1),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--tags',nargs='+',default=['two400','three53']);ap.add_argument('--batch',type=int,default=96);ap.add_argument('--side',type=int,default=192)
    a=ap.parse_args();torch.set_num_threads(3);net=load_encoder(PRETRAINED).cuda().eval()
    for tag in a.tags:run(tag,net,a.side,a.batch)
