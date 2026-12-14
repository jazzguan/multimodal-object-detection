"""CP61: learn an image-conditioned edge likelihood at native resolution.
Each target is observed through shifted scanlines with no marker for the true edge.
Spatial dimensions: instances x sides x tangent x candidate offsets x modalities.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='3'
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time,argparse,json,cv2,numpy as np
from cp22_data import BUILD,CACHE,SPLIT,split,sha,dump
from cp45_panels import arr,read,iou,truth,DEST
from cp25_geometry import corners,center
D=BUILD/'cp61';N=33;R=N//2;T=32;PAD=6;NORMAL=np.array([-1.,-1.,1.,1.])


def axes(rows,size):
    wh=rows[:,3:5]*size;d=np.tile(wh,2)
    step=np.clip(d/67,.8,4.5)
    return step,np.tile(size,2)


def scan(rows,size):
    step,sz=axes(rows,size);xy=corners(rows[:,1:5])*sz
    offset=np.arange(-R-PAD-.5,R+PAD+1.5,dtype='f')
    # N+2*PAD+1 columns of pixels with candidate edges located between them.
    assert len(offset)==N+2*PAD+1
    line=xy[:,:,None,None]+(step*NORMAL)[:,:,None,None]*offset
    u=np.linspace(-.595,.595,T,dtype='f')
    tangent=(np.tile(rows[:,[2,1]],2)*sz[[1,0,3,2]])[:,:,None,None]+(np.tile(rows[:,[4,3]],2)*sz[[1,0,3,2]])[:,:,None,None]*u[None,None,:,None]
    x=np.where(np.array([1,0,1,0])[None,:,None,None],line,tangent)
    y=np.where(np.array([0,1,0,1])[None,:,None,None],line,tangent)
    return np.stack([x,y],-1).astype('f')-.5


def profile(image,rows):
    n=len(rows);h,w=image.shape[:2];grid=scan(rows,[w,h]);m=grid.reshape(-1,N+2*PAD+1,2)
    # Remap in small groups to stay below the OpenCV split-line bound.
    v=np.concatenate([cv2.remap(image,part,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE) for part in np.array_split(m,max(1,(len(m)+13999)//14000))],0)
    v=v.reshape(n*4,T,-1,5).astype('f')/255.
    mu=v.mean((1,2),keepdims=True);scale=v.std((1,2),keepdims=True)+np.array([.04,.04,.04,.02,.022],dtype='f')
    v=np.clip((v-mu)/scale,-5,5);levels=[]
    def stats(x):
        # Contrast and support at a side, in the object core and its extensions.
        core=x[:,3:-3];outside=x[:,[0,1,2,-3,-2,-1]]
        return [core.mean(1),core.max(1),outside.mean(1),core[:,7:-7].mean(1)]
    for d in [1,3,6]:
        b=PAD+1;lo=v[:,:,b-d:b-d+N];hi=v[:,:,b+d-1:b+d-1+N];gradient=hi-lo
        z=np.concatenate([np.sqrt(np.mean(gradient[...,:3]**2,-1,keepdims=True)),np.abs(gradient[...,3:])],-1)
        levels.extend(stats(z));levels.append(gradient[:,3:-3].mean(1))
    light=(v[:,:,PAD:PAD+N]+v[:,:,PAD+1:PAD+1+N])*.5
    levels.extend([light[:,3:-3].mean(1),light[:,3:-3].std(1)])
    return np.concatenate(levels,axis=-1).reshape(n,4,N,-1).astype('f2')


def context(feat,rows,sz):
    h,w,sh,sw=(22,40,9,16) if sz[0]>700 else (11,20,9,16)
    assert feat.shape==(h*w+2*sh*sw,384)
    out=[]
    for j,z in enumerate(np.split(feat.astype('f'),[h*w,h*w+sh*sw])):
        gh,gw=(h,w) if not j else (sh,sw)
        u,v=np.meshgrid((np.arange(gw)+.5)/gw,(np.arange(gh)+.5)/gh)
        x,y,bw,bh=rows[:,1:5].T
        dx=(u.ravel()[None]-x[:,None])/(bw[:,None]*.31+.52/gw)
        dy=(v.ravel()[None]-y[:,None])/(bh[:,None]*.31+.52/gh)
        mass=np.exp(-.5*(dx**2+dy**2)).astype('f');mass/=mass.sum(1,keepdims=True).clip(1e-6)
        out.append(mass@z)
        if not j:out.append(np.broadcast_to(z.mean(0),out[0].shape))
    return np.column_stack(out).astype('f2')


def training(gt,proposal,size,rng):
    g=np.unique(gt,axis=0);b=arr(proposal);n=len(g);idx=np.arange(n)
    wh=g[:,3:5]*size;step,dims=axes(g,size);true=corners(g[:,1:5]);std=np.minimum(6.3,.084*np.tile(wh,2)/step)
    # One broad sample with independent side jitter; one real detection if available.
    simulated=true+np.clip(rng.normal(size=(n,4))*std,-12,12)*step/dims
    assoc=iou(g,b)*(g[:,0,None]==b[None,:,0]);j=(assoc*(.2+b[None,:,5])**.25).argmax(1)
    valid=assoc[idx,j]>.56;actual=corners(b[j,1:5])
    choose=np.where(valid[:,None],actual,true)+rng.normal(size=(n,4)).clip(-3,3)*.25*std*step/dims
    first=np.column_stack((g[:,0],center(simulated),np.zeros(n)));second=np.column_stack((g[:,0],center(choose),np.ones(n)))
    a=np.concatenate([first,second]);step,dims=axes(a,size);off=(np.tile(true,(2,1))-corners(a[:,1:5]))*dims*NORMAL/step
    ok=(a[:,3:5]*size).min(1)>3;return a[ok],off[ok]


def produce(part):
    begin=time.time();D.mkdir(exist_ok=True);isfit=part=='fit';meta=read(CACHE/('fit.json' if isfit else 'holdout.json'))['images']
    src=BUILD/'cp49/mine-e4.json' if isfit else BUILD/'fold0'/f'{part}.json';p=read(src);p=p['records'] if isfit else p
    names=sorted(p);assert set(p)<=set(meta) and len(names)=={'fit':1600,'two400':400,'three53':53}[part]
    def build(item):
        i,n=item;sz=np.array(meta[n]['size']);pic=np.load(CACHE/(n+'.npy'),mmap_mode='r')
        if isfit:rows,off=training(meta[n]['labels'],p[n],sz,np.random.default_rng(6100+i))
        else:rows=arr(p[n]);off=np.zeros((len(rows),4))
        if not len(rows):return None
        token=np.load(BUILD/'cp51/fold0/train/normal'/(n+'.npy'))
        return rows,off,context(token,rows,sz),profile(pic,rows),np.tile(sz,(len(rows),1))
    groups=[];counts=[]
    with ThreadPoolExecutor(4) as executor:
        for j,r in enumerate(executor.map(build,enumerate(names)),1):
            counts.append(len(r[0]) if r is not None else 0)
            if r is not None:groups.append(r)
            if j%200==0:print(part,j,len(names),sum(counts),round(time.time()-begin,1),flush=True)
    r,y,f,x,sz=(np.concatenate(q,0) for q in zip(*groups));assert np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(f).all()
    if not isfit:assert np.array_equal(r,arr([a for n in names for a in p[n]]))
    fn=D/(part+'.npz');tmp=fn.with_suffix('.tmp.npz')
    np.savez(tmp,source=sha(src),code=sha(__file__),split=sha(SPLIT),names=names,counts=counts,rows=r,y=y,feat=f,scan=x,size=sz)
    tmp.replace(fn);print('saved',part,x.shape,round(time.time()-begin,1),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--parts',nargs='+',default=['fit','two400','three53']);a=ap.parse_args()
    for part in a.parts:produce(part)
