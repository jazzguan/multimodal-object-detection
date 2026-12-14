"""Construct held-out background features. The held-out fold is never in a training bank."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import time,json,cv2,numpy as np
from cp40_background import D,images,layers,descriptor,background,split,sha,SPLIT,dump


def channels(x,bg,mad):
    im=layers(x).astype('f');ref=bg.astype('f');sigma=mad.astype('f')
    a=im-ref;norm=a/(sigma*1.8+[12,10,15]);blur=cv2.GaussianBlur(im,(0,0),3.5)
    return np.concatenate([(im-120)/127.,np.clip((im-blur)/60,-2,2),np.clip(a/71.,-2,2),np.clip(norm/4,-2,2)],2).astype('f')


def build():
    a=images();meta=split()[0];names=sorted(a);start=time.time();stats={}
    for f in range(5):
        tr=[n for n in names if meta[n]['fold']!=f];va=[n for n in names if meta[n]['fold']==f]
        bank=np.stack([descriptor(a[n]) for n in tr]);refs=[layers(a[n]) for n in tr]
        out=D/f'fit{f}';out.mkdir(exist_ok=True,parents=True)
        def one(n):
            others=[j for j,s in enumerate(tr) if s!=n]
            bg,mad,ds=background(a[n],bank[others],[refs[i] for i in others]);np.save(out/(n+'.npy'),np.dstack([bg,mad]));return ds
        with ThreadPoolExecutor(4) as w:
            for n,ds in zip(tr,w.map(one,tr),strict=True):stats[f,n]=ds
        print(f,'train',len(tr),'heldout',len(va),round(time.time()-start,2),flush=True)
        dump(out/'meta.json',dict(split=sha(SPLIT),train=tr,val=va))

if __name__=='__main__':build()
