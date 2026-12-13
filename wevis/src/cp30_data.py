"""Scene-disjoint WeVis training, with synchronized ROI and whole-frame views."""
from concurrent.futures import ThreadPoolExecutor
import json
import cv2
import numpy as np
import torch
from cp22_data import BUILD, CACHE, SPLIT, sha, split, read_image
from cp22_refiner import center, corners


class Data:
    def __init__(self,fold=0,workers=4):
        meta,tr,va=split(fold)
        rows={}
        for typ in ('fit','holdout'):
            cache=json.loads((CACHE/(typ+'.json')).read_text())
            assert cache['split_sha256']==sha(SPLIT)
            rows.update(cache['images'])
        self.tr=sorted(tr);self.va=sorted(va);self.meta=meta
        assert set(rows)==set(meta)
        self.gt={n:np.array(r['labels'],np.float32).reshape(-1,5) for n,r in rows.items()}
        self.labels={n:np.unique(self.gt[n],axis=0) for n in tr}
        self.keys=[[] for _ in range(12)]
        for n,g in self.labels.items():
            for c in np.unique(g[:,0]).astype(int):self.keys[c].append(n)
        self.work=ThreadPoolExecutor(max_workers=workers)

    def epoch(self,seed,extra):
        rng=np.random.default_rng(seed)
        names=self.tr.copy()
        for _ in range(extra):names.append(str(rng.choice(self.keys[rng.integers(12)])))
        rng.shuffle(names)
        return names

    def close(self):self.work.shutdown()

    def sample(self,spec):
        n,h,w,seed,crop,flip=spec
        im=np.load(CACHE/(n+'.npy'),mmap_mode='r',allow_pickle=False)
        ih,iw=im.shape[:2]
        if seed is None:
            x=cv2.resize(im,(w,h),interpolation=cv2.INTER_LINEAR)
            if flip:x=x[:,::-1].copy()
            return x,None
        r=np.random.default_rng(seed);g=self.labels[n].copy()
        if crop and r.random()<crop:
            # Vary field of view without cutting a chosen centre out of the sample.
            z=r.uniform(.42,.94);u=r.uniform(.92,1.10)
            cw=min(iw,round(z*iw));ch=min(ih,round(z*ih*u))
            x,y=g[r.integers(len(g)),1:3]*[iw,ih]
            left=int(np.clip(x-r.uniform(.05,.95)*cw,0,iw-cw));top=int(np.clip(y-r.uniform(.05,.95)*ch,0,ih-ch))
            box=(corners(g[:,1:5])*[iw,ih,iw,ih]-[left,top,left,top])/[cw,ch,cw,ch]
            b=center(box.clip(0,1));good=((b[:,2:]*[w,h])>=2).all(1)
            if np.any(good):
                g=g[good];g[:,1:5]=b[good]
                im=im[top:top+ch,left:left+cw]
        mode=cv2.INTER_AREA if crop and r.random()<.24 and im.shape[1]>w else cv2.INTER_LINEAR
        # OpenCV area resize only supports up to four channels in this kernel.
        if mode==cv2.INTER_AREA:
            x=np.concatenate([cv2.resize(v,(w,h),interpolation=mode) for v in (im[:,:,:3],im[:,:,3:])],axis=2)
        else:x=cv2.resize(im,(w,h),interpolation=mode)
        if r.random()<.5:
            x=x[:,::-1].copy();g[:,1]=1-g[:,1]
        return x,g

    def batches(self,names,bs,h,w,seed=None,crop=0.,flip=False):
        rng=np.random.default_rng(seed)
        def queue(i):
            return [self.work.submit(self.sample,(n,h,w,None if seed is None else int(rng.integers(2**31)),crop,flip)) for n in names[i:i+bs]]
        prev=queue(0)
        for i in range(0,len(names),bs):
            jobs=prev;prev=queue(i+bs)
            xx,yy=zip(*(j.result() for j in jobs))
            x=torch.as_tensor(np.stack(xx),device='cuda')
            gt=None if seed is None else [dict(labels=torch.as_tensor(y[:,0],device='cuda',dtype=torch.long),boxes=torch.as_tensor(y[:,1:5],device='cuda')) for y in yy]
            yield names[i:i+bs],x,gt
