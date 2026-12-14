"""Native tiles at train resolution. Same views and fixed size cutoff for every decoder."""
import copy,time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from cp30_views import read as pixels, sources
from cp30_h2 import decode
from cp65_teacher import load
from train_cp65 import encode
from train_cp66 import CONTROL,RUN,W,H,aligned_config,read,dump
from tile_geometry import project_small
from cp30_fusion import iou, merge
from cp45_panels import BUILD,CACHE,DEST,truth
from cp55_route import transfer
from cp65_audit import summarize,difference


def regions(w,h):
    if (w,h)==(640,360):return []
    assert (w,h)==(1920,1080)
    return [(l,t,l+W,t+H) for l in (0,w-W) for t in (0,h-H)]


def clean(rows):
    if not rows:return []
    a=np.array(sorted(rows,key=lambda x:-x[5]),float)
    overlap=iou(a,a)*(a[:,None,0]==a[None,:,0]);keep=[]
    for j in range(len(a)):
        if keep and overlap[j,keep].max()>.55:continue
        keep.append(j)
        if len(keep)==100:break
    return a[keep].tolist()


@torch.inference_mode()
def detect(files,test=False):
    torch.set_num_threads(3);torch.set_float32_matmul_precision('high')
    cfg=aligned_config();base,_=load();base.eval();decoders={}
    if not test:decoders['h2']=base.net.decoder
    for k,path in [('native',RUN/'native-e3.pt'),('control',CONTROL/'control-e3.pt')]:
        if test and k!='native':continue
        ck=torch.load(path,map_location='cpu',weights_only=True)
        assert ck['epoch']==3 and ck['config']==(cfg if k=='native' else cfg['control'])
        decoder=copy.deepcopy(base.net.decoder);decoder.load_state_dict(ck['decoder'],strict=True)
        decoders[k]=decoder.eval()
    out={k:{n:[] for n in files} for k in decoders}
    def get(n):
        x=pixels(n,test,files[n]);h,w=x.shape[:2];r=regions(w,h)
        return n,(w,h),r,np.stack([x[t:b,l:a] for l,t,a,b in r]) if r else None
    names=sorted(files);start=time.monotonic()
    with ThreadPoolExecutor(3) as pool:
        jobs={i:pool.submit(get,n) for i,n in enumerate(names[:5])}
        for i in range(len(names)):
            if i+5<len(names):jobs[i+5]=pool.submit(get,names[i+5])
            n,size,rects,x=jobs.pop(i).result()
            if x is not None:
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    f=encode(base,torch.as_tensor(x,device='cuda'),False)
                    for k,d in decoders.items():
                        raw=decode(d(list(f)),cut=.012,top=100)
                        out[k][n]=clean([box for r,rows in zip(rects,raw,strict=True) for box in project_small(rows,size,r)])
            if (i+1)%100==0:print('images',i+1,len(names),round(time.monotonic()-start,1),flush=True)
    return out


def evaluate():
    pred=detect(sources(0,False));gt=truth()
    sizes={k:v['size'] for k,v in read(CACHE/'holdout.json')['images'].items()}
    names=[n for n in sorted(gt) if sizes[n][0]==1920];assert len(names)==368
    for k,p in pred.items():
        assert set(p)==set(gt) and all(not p[n] for n in gt if n not in names)
        dump(RUN/f'{k}-tiles.json',p)
    result={}
    for tag in ('tiles368','two400','three53'):
        if tag=='tiles368':
            pool={k:{n:p[n] for n in names} for k,p in pred.items()}
        else:
            base=transfer(read(BUILD/'fold0'/f'{tag}.json'),read(DEST/f'cp37-{tag}.json'))
            pool={'cp55':base}
            pool.update({k:merge(base,p,weight=.25,confidence=.2,add=.18) for k,p in pred.items()})
        metrics={k:summarize(p,gt,sizes) for k,p in pool.items()}
        delta={k:difference(metrics['native'],v) for k,v in metrics.items() if k!='native'}
        result[tag]=dict(metrics=metrics,delta=delta)
        for k,v in metrics.items():print(tag,k,round(v['ap'],6),round(v['small75'],6),v['hits'],flush=True)
    dump(RUN/'comparison.json',result)


if __name__=='__main__':evaluate()
