"""Batched H2 test-time views, remapped to original normalized image coordinates."""
from __future__ import annotations
import argparse,json,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import numpy as np
import torch
from cp22_data import ROOT,BUILD,CACHE,SPLIT,sha,dump,split,read_image
from cp30_h2 import Hybrid,create,decode,HASHES
from tile_geometry import crop_grid
from metrics import evaluate_map


def load(folder,ckpt):
    state=torch.load(folder/(ckpt+'.pt'),map_location='cpu',weights_only=True)
    cfg=state['config']
    assert cfg==json.loads((folder/'config.json').read_text())
    assert cfg['split_sha']==sha(SPLIT) and cfg['weight_sha']==HASHES[cfg['model']]
    backbone,_=create(cfg['model'],pretrain=False,queries=cfg['queries'],dn=cfg['dn'])
    model=Hybrid(backbone,not cfg['rgb']);model.load_state_dict(state['net'],strict=True)
    return model.eval().requires_grad_(False).to(device='cuda',memory_format=torch.channels_last),state['epoch'],cfg


def region_boxes(rows,size,region):
    w,h=size;l,t,r,b=region;tw=r-l;th=b-t
    if size==(tw,th):return rows
    results=[]
    for c,x,y,bw,bh,s in rows:
        gap=min(x-bw/2 if l else 1,y-bh/2 if t else 1,
                1-x-bw/2 if r<w else 1,1-y-bh/2 if b<h else 1)
        if gap<=.004 or max(bw,bh)>.65:continue
        results.append([c,(l+x*tw)/w,(t+y*th)/h,bw*tw/w,bh*th/h,s*min(1.,.4+gap*16)])
    return results


def read(n,test,filename):
    if test:return read_image(ROOT/'data/Test1000',filename)
    return np.load(CACHE/(n+'.npy'),mmap_mode='r',allow_pickle=False)


def transform(n,pixels,sz,tile,flip):
    ih,iw=pixels.shape[:2]
    regions=crop_grid((iw,ih),.28,center=True) if tile else [(0,0,iw,ih)]
    frames=[]
    for l,t,r,b in regions:
        im=cv2.resize(pixels[t:b,l:r],sz,interpolation=cv2.INTER_LINEAR)
        frames.append(im[:,::-1] if flip else im)
    return (n,(iw,ih),regions,frames)


def chunks(names,files,test,view,bs):
    w,h,flip,tile=view
    def work(n):return transform(n,read(n,test,files[n]),(w,h),tile,flip)
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs={i:pool.submit(work,n) for i,n in enumerate(names[:10])}
        pending=[]
        for i,n in enumerate(names):
            name,sz,regions,frames=jobs.pop(i).result()
            if i+10<len(names):jobs[i+10]=pool.submit(work,names[i+10])
            for region,im in zip(regions,frames):
                pending.append((name,sz,region,im))
                if len(pending)==bs:yield pending;pending=[]
        if pending:yield pending


@torch.inference_mode()
def infer(model,names,files,test,view,bs,cut,top):
    result={n:[] for n in names};start=time.time();seen=0
    for block in chunks(names,files,test,view,bs):
        x=torch.as_tensor(np.stack([s[-1] for s in block]),device='cuda')
        with torch.autocast('cuda',dtype=torch.bfloat16):p=model(x)
        for (n,sz,region,_),rows in zip(block,decode(p,view[2],cut,top)):
            result[n].extend(region_boxes(rows,sz,region))
        seen+=len(block)
        if seen%400==0:print('inferred',view,seen,round(time.time()-start,1),flush=True)
    for n,rows in result.items():rows.sort(key=lambda r:-r[5])
    return result


def view_config(key):
    spec=key.lstrip('t').rstrip('f');w,h=map(int,spec.split('x'))
    assert w%32==h%32==0 and w>0 and h>0
    assert key in (spec,'t'+spec,spec+'f','t'+spec+'f')
    return w,h,key.endswith('f'),key.startswith('t')


def sources(fold,test):
    if test:
        files={p.stem:p.name for p in (ROOT/'data/Test1000/visible').iterdir() if p.suffix.lower() in {'.jpg','.jpeg','.png'}}
        assert len(files)==1000
        return files
    meta,_,va=split(fold);return {n:meta[n]['name'] for n in va}


def main(a):
    from cp22_data import labels
    torch.set_num_threads(3);torch.set_float32_matmul_precision('high')
    if a.memory:torch.cuda.set_per_process_memory_fraction(a.memory)
    folder=BUILD/a.name
    model,epoch,cfg=load(folder,a.checkpoint)
    checksum=sha(folder/(a.checkpoint+'.pt'))
    files=sources(cfg['fold'],a.test);names=sorted(files)
    if a.limit:
        assert not a.test
        names=names[:a.limit]
    dest=folder/('test' if a.test else 'views')/f'e{epoch}'
    if a.limit:dest=dest/f'smoke-{a.limit}'
    dest.mkdir(parents=True,exist_ok=True)
    for key in a.views:
        view=view_config(key);pred_path=dest/(key+'.json');info_path=dest/(key+'.info.json')
        info=dict(checksum=checksum,view=key,epoch=epoch,test=a.test,cut=a.cut,top=a.top,batch=a.batch,n=len(names),implementation=sha(__file__))
        if pred_path.exists() and info_path.exists():
            old=json.loads(info_path.read_text())
            if old['spec']!=info or old['sha256']!=sha(pred_path):raise ValueError('Cached data differ: '+str(pred_path))
            print('cached',key,flush=True);continue
        start=time.time();pred=infer(model,names,files,a.test,view,a.batch,a.cut,a.top)
        dump(pred_path,pred)
        m=None if a.test else evaluate_map([pred[n] for n in names],[labels(n) for n in names])
        dump(info_path,dict(spec=info,metrics=m,sha256=sha(pred_path)))
        print('view',epoch,key,len(names),sum(map(len,pred.values())),round(time.time()-start,1),
              None if m is None else round(m['map50_95'],6),round(torch.cuda.max_memory_allocated()/2**20),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--name',required=True);cli.add_argument('--checkpoint',default='best')
    cli.add_argument('--views',nargs='+',default=['1152x704','1152x704f','1408x832','1408x832f','t1152x704'])
    cli.add_argument('--test',action='store_true');cli.add_argument('--batch',type=int,default=4)
    cli.add_argument('--limit',type=int);cli.add_argument('--top',type=int,default=120);cli.add_argument('--cut',type=float,default=.012)
    cli.add_argument('--memory',type=float,help='Optional fraction of GPU memory available to this process')
    main(cli.parse_args())
