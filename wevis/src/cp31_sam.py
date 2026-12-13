"""Independent segmentation measurements for WeVis box proposals.

One 1024 canvas contains 4 x 4 local views from individual images. All crops
and box prompts are determined by detector outputs. No ground truth at inference.
"""
import argparse, json, time
from contextlib import nullcontext
from pathlib import Path
import numpy as np
import torch
import cv2
from cp22_data import CACHE,BUILD,ROOT,sha,dump
from cp22_refiner import corners

SAM_DIR=ROOT/'work/external/sam21-tiny'
MODEL_SHA='48c14467e5cf9e51870511feb72c89688e82dd74523142c0538b663e193ac2a7'


def patch(im,rect,side,context=1.94):
    ih,iw=im.shape[:2]
    x,y,w,h=np.array(rect)*[iw,ih,iw,ih]
    w=max(w,1.);h=max(h,1.)
    scale=np.array([max(w,h*.50),max(h,w*.50)])*context
    origin=np.array([x,y])-.5*scale
    # Endpoints are continuous edge coordinates. OpenCV samples pixel centres.
    sx,sy=scale/side
    mat=np.array([[sx,0,origin[0]+sx/2-.5],[0,sy,origin[1]+sy/2-.5]])
    tile=cv2.warpAffine(im,mat,(side,side),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)
    size=np.array([w,h])/scale
    prompt=np.r_[.5-.5*size,.5+.5*size]
    return tile,prompt


def assemble(items,grid=4,context=1.94):
    if 1024%grid:raise ValueError(grid)
    side=1024//grid
    canvas=np.zeros((1024,1024,3),np.uint8);prompts=[]
    for i,(image,box) in enumerate(items):
        yi,xi=divmod(i,grid);x=xi*side;y=yi*side
        tile,rect=patch(image,box,side,context)
        canvas[y:y+side,x:x+side]=tile
        prompts.append(rect*side+[x,y,x,y])
    return canvas,np.asarray(prompts,np.float32)


class Segment:
    def __init__(self,device='cpu',threads=6):
        torch.set_num_threads(threads)
        from transformers import Sam2Model
        if sha(SAM_DIR/'model.safetensors')!=MODEL_SHA:raise RuntimeError('Check SAM weights')
        self.net=Sam2Model.from_pretrained(SAM_DIR,local_files_only=True).to(device).eval()
        self.dev=device
        self.mean=torch.tensor([.485,.456,.406],device=device)[None,:,None,None]
        self.std=torch.tensor([.229,.224,.225],device=device)[None,:,None,None]

    @torch.inference_mode()
    def predict(self,canvas,prompts,chunk=8,multi=False):
        image=torch.as_tensor(canvas,device=self.dev).permute(2,0,1)[None].float()/255
        image=((image-self.mean)/self.std).contiguous()
        boxes=torch.as_tensor(prompts,device=self.dev)[None]
        amp=nullcontext() if self.dev=='cpu' else torch.autocast('cuda',dtype=torch.bfloat16)
        with amp:
            feats=self.net.get_image_embeddings(image)
            results=[]
            for b in boxes.split(chunk,dim=1):
                z=self.net(image_embeddings=list(feats),input_boxes=b,multimask_output=multi)
                results.append((z.pred_masks[0].float().cpu(),z.iou_scores[0].float().cpu()))
        a,b=zip(*results)
        return torch.cat(a).numpy(),torch.cat(b).numpy()


def measure_mask(logits,confidence,prompt,slot,grid=4):
    # Isolate only the prompted tile; derive robust and extreme foreground bounds.
    tile_size=logits.shape[-1]//grid
    y,x=divmod(slot,grid)
    z=logits[y*tile_size:(y+1)*tile_size,x*tile_size:(x+1)*tile_size]
    rect=prompt/(1024/grid)-[x,y,x,y]
    side=192;z=cv2.resize(z,(side,side),interpolation=cv2.INTER_LINEAR)
    mask=z>0;box=rect*side
    lo=np.floor(box[:2]).astype(int);hi=np.ceil(box[2:]).astype(int)
    base=np.zeros_like(mask);base[lo[1]:hi[1],lo[0]:hi[0]]=1
    core=np.count_nonzero(base&mask)
    n=int(mask.sum());area=int(base.sum())
    dims=box[2:]-box[:2]
    stab=float((z>1).sum()/max(1,(z>-1).sum()))
    info=[float(confidence),stab,core/max(n,1),core/max(area,1),core/max(1,n+area-core)]
    if core<8:return [*info,*([0.]*16)]
    # Keep foreground connected to the proposal, suppressing remote pieces.
    count,component,stats,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8),8)
    hits=np.bincount(component[base&mask],minlength=count)
    keep=hits>=max(3,core*.015);keep[0]=False
    mask=keep[component]
    def limits(m,frac):
        edges=[]
        for axis in [0,1]:
            sm=np.cumsum(m.sum(axis=axis));c=sm[-1]
            if c==0:return np.zeros(4,dtype=float)
            edges.append([np.searchsorted(sm,frac*c,side='right'),np.searchsorted(sm,(1-frac)*c)+1])
        edges=np.array(edges).T.flatten()
        return ((edges-box)/np.tile(dims,2)).clip(-.6,.6)
    offset=limits(mask,0.)
    robust=limits(mask,.004)
    conservative=limits((z>1)&mask,.001)
    relaxed=limits((z> -1)&(cv2.dilate(mask.astype(np.uint8),np.ones((5,5),np.uint8))>0),.001)
    return [*info,*map(float,np.concatenate([offset,robust,conservative,relaxed]))]


def samples(rows,cut=.06,test=False,limit=0):
    # Keep deterministic ordering and never seed proposals with ground truth.
    seen=0
    for n in sorted(rows):
        indices=[i for i,r in enumerate(rows[n]) if r[5]>=cut]
        if not indices:continue
        if test:
            im=cv2.imread(str(ROOT/'data/Test1000/visible'/(n+'.png')),cv2.IMREAD_COLOR)
            if im is None:raise FileNotFoundError(n)
            im=im[:,:,::-1].copy()
        else:im=np.load(CACHE/(n+'.npy'),mmap_mode='r',allow_pickle=False)[:,:,:3]
        for i in indices:
            yield (n,i), (im,rows[n][i][1:5])
            seen+=1
            if limit and seen>=limit:return


def run(a):
    import itertools
    directory=BUILD/a.name;directory.mkdir(exist_ok=True)
    source=a.input if a.input else BUILD/'cp24-rank'/f'all-65-{a.tag}.json'
    path=directory/(a.tag+'.json');meta=directory/(a.tag+'.meta.json')
    rows=json.loads(source.read_text());test=a.tag=='test'
    assert len(rows)=={'two400':400,'three53':53,'test':1000}[a.tag]
    config=dict(model=MODEL_SHA,input_sha=sha(source),cut=a.cut,context=a.context,grid=a.grid,limit=a.limit,device=a.device)
    if meta.exists():assert json.loads(meta.read_text())==config
    else:dump(meta,config)
    result=json.loads(path.read_text()) if path.exists() else {n:[None]*len(r) for n,r in rows.items()}
    model=Segment(a.device,a.threads)
    items=samples(rows,a.cut,test,a.limit);bs=a.grid**2;start=time.time();processed=0
    while True:
        batch=list(itertools.islice(items,bs))
        if not batch:break
        if all(result[n][i] is not None for (n,i),_ in batch):continue
        canvas,prompts=assemble([item for key,item in batch],a.grid,a.context)
        masks,quality=model.predict(canvas,prompts,chunk=a.chunk)
        assert masks.shape[:2]==(len(batch),1) and np.isfinite(quality).all()
        for j,((n,i),_) in enumerate(batch):
            result[n][i]=measure_mask(masks[j,0],quality[j,0],prompts[j],j,a.grid)
        processed+=len(batch)
        if processed==bs or processed%(bs*10)==0:
            print(a.tag,processed,'elapsed',round(time.time()-start,1),'per second',round(processed/(time.time()-start),2),flush=True)
            dump(path,result)
    dump(path,result)
    print('DONE',sum(f is not None for values in result.values() for f in values),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--tag',choices=['two400','three53','test'],default='two400')
    cli.add_argument('--name',default='cp31-sam4x4');cli.add_argument('--input',type=Path)
    cli.add_argument('--cut',type=float,default=.06);cli.add_argument('--grid',type=int,default=4)
    cli.add_argument('--context',type=float,default=1.94);cli.add_argument('--limit',type=int,default=0)
    cli.add_argument('--threads',type=int,default=6);cli.add_argument('--chunk',type=int,default=8)
    cli.add_argument('--device',default='cpu',choices=['cpu','cuda']);run(cli.parse_args())
