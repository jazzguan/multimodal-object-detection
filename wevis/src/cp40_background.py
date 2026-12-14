"""Training-only scene memory. Detect foreground on static camera sequences.

References are selected by visual similarity, never by filename or ordering.
Each query is compared only with images from its training partition.
"""
import numpy as np,cv2,json,time
from concurrent.futures import ThreadPoolExecutor
from cp22_data import CACHE,BUILD,split,dump,sha,SPLIT

D=BUILD/'cp40'


def images():
    return {n:np.load(CACHE/(n+'.npy')) for tag in ('fit','holdout')
            for n,m in json.loads((CACHE/(tag+'.json')).read_text())['images'].items() if m['size']==[640,360]}


def descriptor(x):
    a=cv2.resize(x[:,:,:3],(32,18),interpolation=cv2.INTER_AREA).astype('f')
    v=a.mean(2);v=(v-v.mean())/(v.std()+12)
    return np.concatenate([v[:,:,None],(a-125)/190],2).ravel()


def layers(x):
    return np.dstack([cv2.cvtColor(x[:,:,:3],cv2.COLOR_RGB2GRAY),x[:,:,3:]])


def align(ref,im,pts):
    back=ref[:,:,0].copy();front=im[:,:,0].copy()
    p,good,e=cv2.calcOpticalFlowPyrLK(front,back,pts,None,winSize=(17,17),maxLevel=2)
    mask=good[:,0].astype(bool)&(e[:,0]<25)
    if mask.sum()<12:return ref
    m,used=cv2.estimateAffinePartial2D(pts[mask],p[mask],method=cv2.RANSAC,ransacReprojThreshold=1.3)
    if m is None or int(used.sum())<10 or np.max(abs(m[:,:2]-np.eye(2)))>.05:return ref
    return cv2.warpAffine(ref,m,(im.shape[1],im.shape[0]),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)


def background(x,bank,refs):
    z=descriptor(x);ds=np.sqrt(((bank-z)**2).sum(1)/576)
    ids=np.argsort(ds)[:11];im=layers(x);pts=cv2.goodFeaturesToTrack(im[:,:,0],220,.004,9)
    mats=[]
    for i in ids:
        reg=align(refs[i],im,pts) if pts is not None else refs[i]
        a=reg[::6,::6,:2].astype('f');b=im[::6,::6,:2].astype('f')
        ma=a.mean((0,1));mb=b.mean((0,1));scale=((b.std((0,1))+2)/(a.std((0,1))+2)).clip(.66,1.5)
        lut=np.clip((np.arange(256)[:,None]-ma)*scale+mb,0,255).round().astype('uint8')
        mats.append(np.stack([lut[reg[:,:,0],0],lut[reg[:,:,1],1],reg[:,:,2]],2))
    st=np.stack(mats,axis=-1);k=len(ids)//2
    bg=np.partition(st,k,axis=-1)[...,k].copy();dev=np.abs(st.astype('i2')-bg[...,None]).astype('uint8')
    mad=np.partition(dev,k,axis=-1)[...,k].copy()
    return bg,mad,ds[ids].tolist()


def generate():
    a=images();meta=split()[0];names=sorted(a);D.mkdir(exist_ok=True,parents=True);start=time.time();stats={}
    for f in range(5):
        tr=[n for n in names if meta[n]['fold']!=f];va=[n for n in names if meta[n]['fold']==f]
        bank=np.stack([descriptor(a[n]) for n in tr]);refs=[layers(a[n]) for n in tr]
        def one(n):
            bg,mad,ds=background(a[n],bank,refs);np.save(D/(n+'.npy'),np.dstack([bg,mad]));return ds
        with ThreadPoolExecutor(4) as w:
            for n,ds in zip(va,w.map(one,va),strict=True):stats[n]=ds
        print(f,len(va),round(time.time()-start,2),np.round(np.percentile([stats[n][-1] for n in va],[10,50,90]),3),flush=True)
    dump(D/'background.json',dict(split=sha(SPLIT),distances=stats))

if __name__=='__main__':generate()
