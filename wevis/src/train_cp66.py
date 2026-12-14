"""CP66: native 1152x704 subframes, paired with CP65's non-distilled control."""
import argparse,random,time
from pathlib import Path
import numpy as np
import torch
from cp22_data import CACHE, BUILD, dump, sha
from cp65_teacher import config, load, read, Data
from train_cp65 import Arm, encode, SEED, EPOCHS, BATCH, RUN as CONTROL, atomic_save
from tile_geometry import visible_labels

RUN=BUILD/'cp66-native-f0-v1'
W,H=1152,704


def aligned_config():
    src=Path(__file__)
    c=config()
    c.update(epochs=EPOCHS,seed=SEED,batch=BATCH,train=sha(src.with_name('train_cp65.py')))
    assert c==read(CONTROL/'config.json')
    return dict(control=c,code=sha(src),tile=sha(src.with_name('tile_geometry.py')),epochs=EPOCHS,width=W,height=H)


def sample(data,n,seed):
    x=np.load(CACHE/(n+'.npy'),mmap_mode='r',allow_pickle=False)
    h,w=x.shape[:2];g=data.labels[n]
    if (w,h)==(640,360):
        return data.sample((n,H,W,None,0,False))[0],g
    assert (w,h)==(1920,1080) and len(g)
    rng=np.random.default_rng(seed)
    weight=1/np.sqrt(np.maximum(g[:,3]*g[:,4]*w*h,24**2))
    _,cx,cy,_,_=g[rng.choice(len(g),p=weight/weight.sum())]
    l=int(np.clip(round(cx*w-rng.uniform(.12,.88)*W),0,w-W))
    t=int(np.clip(round(cy*h-rng.uniform(.12,.88)*H),0,h-H))
    labels=visible_labels(g,(w,h),(l,t,l+W,t+H),.20)
    if not labels:
        # Keep full-frame samples when the only annotated item is extremely thin.
        return data.sample((n,H,W,None,0,False))[0],g
    return x[t:t+H,l:l+W],np.asarray(labels,dtype=np.float32)


def train(resume=False):
    torch.set_num_threads(3);torch.set_float32_matmul_precision('high')
    cfg=aligned_config();data=Data();base,criterion=load();base.eval()
    arm=Arm(base);base.requires_grad_(False)
    RUN.mkdir(exist_ok=resume)
    first=1
    if resume:
        state=torch.load(RUN/'last.pt',map_location='cpu',weights_only=True)
        assert state['config']==cfg==read(RUN/'config.json')
        arm.restore(state['arm']);first=state['epoch']+1;del state
    else:dump(RUN/'config.json',cfg)
    for e in range(first,EPOCHS+1):
        rng=random.Random(SEED+e);ids=data.tr.copy();rng.shuffle(ids)
        flips=[0,1]*(len(ids)//BATCH//2);rng.shuffle(flips)
        start=time.monotonic();loss=torch.zeros((),device='cuda');count=native=0
        def submit(i):
            return [data.work.submit(sample,data,n,SEED+e*5000+i+k) for k,n in enumerate(ids[i:i+BATCH])]
        jobs=submit(0)
        for j,flip in enumerate(flips,1):
            current=jobs;jobs=submit(j*BATCH)
            images,labels=zip(*(z.result() for z in current))
            native+=sum(isinstance(x,np.memmap) for x in images)
            pixels=torch.as_tensor(np.stack(images),device='cuda')
            if flip:pixels=pixels.flip(2)
            gt=[]
            for row in labels:
                r=torch.as_tensor(row,device='cuda');count+=len(row)
                if flip:r[:,1]=1-r[:,1]
                gt.append(dict(labels=r[:,0].long(),boxes=r[:,1:]))
            step=(e-1)*len(flips)+j;seed=SEED+step*3;torch.manual_seed(seed)
            with torch.autocast('cuda',dtype=torch.bfloat16):features=encode(base,pixels,True)
            stats=arm.update(features,gt,criterion,None,step,seed+1);loss+=stats[0]
            if j==1 or j%20==0:
                dt=time.monotonic()-start
                state=dict(epoch=e,update=j,total=len(flips),phase='training',seconds=dt,ips=j*BATCH/dt,
                           boxes=count,native=native,loss=float(loss/j),peak_mib=round(torch.cuda.max_memory_allocated()/2**20))
                dump(RUN/'state.json',state);print('TRAIN',e,j,native,count,round(state['loss'],4),round(dt,1),flush=True)
        assert native>1400
        atomic_save(RUN/f'native-e{e}.pt',dict(config=cfg,epoch=e,decoder=arm.ema.state_dict()))
        atomic_save(RUN/'last.pt',dict(config=cfg,epoch=e,arm=arm.checkpoint()))
        dump(RUN/f'train{e}.json',state)
        dump(RUN/'state.json',dict(state,phase='trained' if e==EPOCHS else 'saved'))
    data.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--resume',action='store_true');train(**vars(p.parse_args()))
