"""Conservative image verification: preserve membership, never change predicted class."""
import numpy as np
import torch
from concurrent.futures import ThreadPoolExecutor
from cp22_data import CACHE, ROOT, SPLIT, sha, split, read_image
from cp22_refiner import crop
from cp23_verifier import Verifier, PRETRAINED_SHA


def load_verifier(path):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    if ck['cfg']['source_sha256']!=PRETRAINED_SHA or ck['cfg']['split_sha256']!=sha(SPLIT):
        raise ValueError('Wrong encoder or split')
    model=Verifier()
    state=model.state_dict()
    if set(ck['head'])!={k for k in state if not k.startswith('encoder.')}:
        raise ValueError('Incomplete head')
    state.update(ck['head'])
    model.load_state_dict(state,strict=True)
    return model.cuda().eval(),ck['cfg']['side']


@torch.inference_mode()
def verify_rows(predictions,checkpoint,test=False,batch=48):
    torch.set_num_threads(4)
    model,side=load_verifier(checkpoint)
    names=sorted(predictions)
    if test:
        directory=ROOT/'data/Test1000'
        files={p.stem:p.name for p in (directory/'visible').iterdir() if p.suffix.lower() in ('.jpg','.jpeg','.png')}
        if len(names)!=1000 or set(names)!=set(files):raise ValueError('Test set mismatch')
    elif not set(names)<=set(split()[2]):raise ValueError('Expected validation images only')
    def patches(n):
        if not predictions[n]:return []
        image=read_image(directory,files[n]) if test else np.load(CACHE/(n+'.npy'),mmap_mode='r',allow_pickle=False)
        return [(n,int(r[0]),crop(image,r[1:5],side)) for r in predictions[n]]
    out={n:[] for n in names}
    def flush(items):
        x=torch.as_tensor(np.stack([row[2] for row in items]),device='cuda')
        logits=(model(x)+model(x.flip(2)))*.5
        prob=(logits[:,:13]/1.5).softmax(1)
        y=torch.tensor([row[1] for row in items],device='cuda')
        scores=torch.stack([prob.gather(1,y[:,None]).flatten(),prob[:,12],logits[:,13].sigmoid()],1).cpu().numpy()
        if not np.isfinite(scores).all():raise ValueError('Invalid verifier output')
        for row,s in zip(items,scores,strict=True):out[row[0]].append(s.tolist())
    todo=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for j in range(0,len(names),32):
            for items in pool.map(patches,names[j:j+32]):
                todo.extend(items)
                while len(todo)>=batch:
                    flush(todo[:batch])
                    del todo[:batch]
            if j%160==0:print('CP23',min(j+32,len(names)),len(names),flush=True)
        if todo:flush(todo)
    return out


def adjust(predictions, evidence, strength=.25, localization=0.):
    out={}
    for n,rows in predictions.items():
        new=[]
        for row,(p,bg,iou) in zip(rows,evidence[n],strict=True):
            factor=(.15+.85*p)**strength * np.exp(localization*(iou-1.))
            new.append([*row[:5],float(row[5]*factor)])
        out[n]=sorted(new,key=lambda r:-r[5])
    return out
