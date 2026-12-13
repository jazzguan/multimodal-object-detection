"""RGB, IR and depth for the WeVis split. Paths are relative to this checkout."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import os
import time
import numpy as np
import cv2

ROOT = Path(__file__).resolve().parents[2]
WV = ROOT / 'wevis'
BUILD = WV / 'build' / 'cp22'
CACHE = BUILD / 'triplets-v1'
SPLIT = WV / 'splits/groups.json'
cv2.setNumThreads(1)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def dump(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2), encoding='utf8')
    tmp.replace(path)


def split(fold=0):
    rows = json.loads(SPLIT.read_text(encoding='utf8'))['images']
    meta = {Path(r['name']).stem:r for r in rows}
    train = [n for n,r in meta.items() if r['fold'] != fold]
    val = [n for n,r in meta.items() if r['fold'] == fold]
    scenes = lambda names: {meta[n]['scene_group'] for n in names}
    if (len(rows),len(meta),len(train),len(val)) != (2000,2000,1600,400) or scenes(train) & scenes(val):
        raise ValueError('Expected WeVis 1600/400 with no common scene')
    return meta, train, val


def read_image(root, filename):
    v = cv2.imread(str(root/'visible'/filename), cv2.IMREAD_COLOR)
    ir = cv2.imread(str(root/'infrared'/filename), cv2.IMREAD_GRAYSCALE)
    d = cv2.imread(str(root/'depth'/filename), cv2.IMREAD_UNCHANGED)
    if v is None or ir is None or d is None or v.shape[:2]!=ir.shape or ir.shape!=d.shape[:2]:
        raise ValueError(f'Missing or misaligned triplet {filename}')
    if d.ndim==3:
        d = cv2.cvtColor(d,cv2.COLOR_BGR2GRAY)
    if d.dtype==np.uint16:
        # Zero is an invalid pixel. Preserve distance edges without estimating from test data.
        d = cv2.convertScaleAbs(d, alpha=255./20000.)
    if d.dtype!=np.uint8:
        raise TypeError(str(d.dtype))
    arr = np.empty((*ir.shape,5),dtype='uint8')
    arr[:,:,:3] = v[:,:,::-1]
    arr[:,:,3] = ir
    arr[:,:,4] = d
    return arr


def labels(name):
    data = []
    for row in (ROOT/'data/Train2000/labels'/f'{name}.txt').read_text(encoding='utf-8-sig').splitlines():
        if not row.strip():
            continue
        c,x,y,w,h = map(float,row.split())
        if not (c.is_integer() and 0<=c<12 and w>0 and h>0 and np.isfinite([x,y,w,h]).all()):
            raise ValueError(name)
        x1,y1,x2,y2 = max(x-w/2,0.),max(y-h/2,0.),min(x+w/2,1.),min(y+h/2,1.)
        if x2>x1 and y2>y1:
            data.append([int(c),(x1+x2)/2,(y1+y2)/2,x2-x1,y2-y1])
    return np.asarray(data,dtype=np.float32).reshape(-1,5)


def cache_entry(item):
    n,r = item
    src = ROOT/'data/Train2000'
    path = CACHE/(n+'.npy')
    if not path.exists() or any((src/m/r['name']).stat().st_mtime > path.stat().st_mtime for m in ('visible','infrared','depth')):
        a = read_image(src,r['name'])
        tmp=path.with_suffix('.tmp.npy')
        np.save(tmp,a,allow_pickle=False)
        tmp.replace(path)
    a = np.load(path,mmap_mode='r',allow_pickle=False)
    if a.ndim!=3 or a.shape[-1]!=5 or a.dtype!=np.uint8:
        raise ValueError(path)
    return n, {'size':[a.shape[1],a.shape[0]], 'labels':labels(n).tolist(), **r}


def build():
    meta,train,val=split()
    CACHE.mkdir(parents=True,exist_ok=True)
    start=time.time()
    for name,group in [('fit',train),('holdout',val)]:
        print(f'{name} {len(group)} images, {len(set(meta[n]["scene_group"] for n in group))} scenes',flush=True)
        out={}
        with ThreadPoolExecutor(max_workers=6) as pool:
            for i,(n,r) in enumerate(pool.map(cache_entry,[(n,meta[n]) for n in group]),1):
                out[n]=r
                if i%100==0:
                    print(f'{name} {i}/{len(group)} {time.time()-start:.1f}s',flush=True)
        counts=np.bincount([int(b[0]) for r in out.values() for b in r['labels']],minlength=12)
        print(name,counts.tolist(),sum(counts),flush=True)
        expected=json.loads(SPLIT.read_text())['fold_class_box_counts']
        if not np.array_equal(counts,expected[0] if name=='holdout' else np.sum(expected[1:],axis=0)):
            raise ValueError('Mismatch with WeVis label counts')
        dump(CACHE/(name+'.json'),dict(split_sha256=sha(SPLIT),images=out))


if __name__=='__main__':
    build()
