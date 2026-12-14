"""Native-pixel evidence at each box edge, with noise-robust statistics.

For each candidate we inspect a narrow stripe across the four boundaries in
RGB, IR and the original depth. No resizing of the full frame; gradients and
relative depth jumps are measured on both sides of the proposed boundary.
"""
from __future__ import annotations
import cv2,numpy as np,time,json,argparse
from concurrent.futures import ThreadPoolExecutor
from cp22_data import ROOT,BUILD,WV,CACHE,split,sha,dump,SPLIT
from cp45_panels import arr,read
from cp25_geometry import corners
D=BUILD/'cp56'

def load(n,meta):
    f=meta[n]['name'];pic=np.load(CACHE/(n+'.npy'),mmap_mode='r');h,w=pic.shape[:2]
    depth=cv2.imread(str(ROOT/'data/Train2000/depth'/f),cv2.IMREAD_UNCHANGED)
    if depth.ndim>2:depth=cv2.cvtColor(depth,cv2.COLOR_BGR2GRAY)
    if depth.dtype==np.uint8:depth=depth.astype(np.uint16)*70
    assert depth.shape==(h,w)
    return pic,depth


def stripes(b,sz):
    # Outward normal relative to proposal: negative values point inside.
    # Include points along the extended line to measure non-object edges.
    edges=corners(b[:,1:5])*np.tile(sz,2);t=np.linspace(-.68,.68,42,dtype='f')[None,:,None]
    step=np.clip(np.tile(b[:,3:5]*sz,2)*.025,.90,3.6)
    band=np.arange(-7,8,dtype='f')[None,None,:]
    x,y,w,h=(b[:,1:5]*np.tile(sz,2)).T;xx=x[:,None,None]+w[:,None,None]*t;yy=y[:,None,None]+h[:,None,None]*t
    patches=[]
    for k in range(4):
        perp=edges[:,k,None,None]+step[:,k,None,None]*band*(1. if k>1 else -1.)
        uv=(perp,yy) if k%2==0 else (xx,perp)
        patches.append(np.stack(np.broadcast_arrays(*uv),axis=-1))
    grid=np.stack(patches,axis=1).astype('f')-.5
    return grid,step


def channel_data(pic,dep,grid):
    m=grid.reshape(-1,15,2)
    v=cv2.remap(pic[:,:,:4],m,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).astype('f')
    depth=cv2.remap(dep,m,None,cv2.INTER_NEAREST,borderMode=cv2.BORDER_REPLICATE).astype('f')
    # RGB intensity and color gradient; thermal, log depth, depth validity.
    diff=np.diff(v,axis=1);valid=(depth>0).astype('f');near=valid[:,:-1]*valid[:,1:]
    rgb=np.linalg.norm(diff[:,:,:3],axis=2);ir=np.abs(diff[:,:,3]);dv=np.abs(np.diff(np.log1p(depth),axis=1))*near
    grad=np.stack((np.log1p(rgb/8.),np.log1p(ir/3.),np.log1p(dv*40.),np.abs(np.diff(valid,axis=1))),axis=-1)
    return grad.reshape(*grid.shape[:3],14,4)


def summaries(q,step):
    med=q[:,:,6:-6];outside=np.concatenate((q[:,:,:5],q[:,:,-5:]),2)
    parts=[];profile=med.mean(2);other=outside.mean(2)
    for x in [profile,profile-other,.5*profile+.5*med.max(2)]:
        base=x.mean(2);scale=x.std(2)+.04;contrast=(x-base[:,:,None])/scale[:,:,None]
        center=x[:,:,5:9];peak=contrast[:,:,4:10].max(2);loc=(contrast.argmax(2)-6.5)/7.
        zn=np.maximum(0.,contrast);pos=((np.arange(14)-6.5)[None,None,:,None]*zn).sum(2)/zn.sum(2).clip(.1)
        skew=(x[:,:,7:10].mean(2)-x[:,:,4:7].mean(2))/scale
        parts.extend([base,scale,center.mean(2),center.max(2),peak,contrast.max(2),abs(loc),abs(pos),skew])
    # Normalized edge evidence across independent modalities, aggregated along the line.
    pg=(profile-profile.mean(2,keepdims=True))/(profile.std(2,keepdims=True)+.04)
    for a,b in [(0,1),(0,2),(0,3),(1,2)]:
        product=np.minimum(pg[:,:,:,a],pg[:,:,:,b]);parts.append(np.stack((product[:,:,5:9].max(2),product.max(2),(pg[:,:,:,a]*pg[:,:,:,b]).mean(2)),2))
    z=np.concatenate(parts,2);result=np.concatenate([z.mean(1),z.std(1),z.min(1),z.max(1),z[:,[0,2]].mean(1),z[:,[1,3]].mean(1)],1)
    return result.astype('f')


def compute(pic,depth,boxes):
    if not len(boxes):return np.empty((0,720),'f')
    grids,step=stripes(arr(boxes),[pic.shape[1],pic.shape[0]])
    return summaries(channel_data(pic,depth,grids),step)


def run():
    meta,tr,va=split();t0=time.time();D.mkdir(exist_ok=True)
    paths={'two':BUILD/'fold0/two400.json','three':BUILD/'fold0/three53.json','strong':BUILD/'cp45/strong-two400.json','strong53':BUILD/'cp45/strong-three53.json'}
    data={k:read(path) for k,path in paths.items()};result={k:[] for k in data}
    def one(n):
        pic,depth=load(n,meta);return {k:compute(pic,depth,p[n]) for k,p in data.items() if n in p}
    with ThreadPoolExecutor(4) as pool:
        for j,a in enumerate(pool.map(one,sorted(va)),1):
            for k,z in a.items():result[k].append(z)
            if j%100==0:print(j,round(time.time()-t0,1),flush=True)
    for k,items in result.items():
        v=np.vstack(items);names=sorted(data[k]);counts=[len(data[k][n]) for n in names]
        assert v.shape==(sum(counts),720) and np.isfinite(v).all()
        np.savez(D/(k+'.npz'),names=names,counts=counts,source=sha(paths[k]),code=sha(__file__),x=v)
    print('DONE',round(time.time()-t0,1),flush=True)
if __name__=='__main__':run()
