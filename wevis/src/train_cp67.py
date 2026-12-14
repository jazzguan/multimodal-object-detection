"""Four separate WeVis heads trained on aligned samples; Fold 0, Train2000 only."""
import argparse,time
from pathlib import Path
import numpy as np
import torch
from cp22_data import BUILD,CACHE,SPLIT,sha,split,dump
from cp45_panels import read,truth,DEST
from cp67_cache import DIR
from cp67_model import TokenDetector,BRANCHES
from train_cp63 import Arm,save,schedule
from cp55_route import transfer
from cp51_eval import cover
from pool_metrics import map_on

RUN=BUILD/'cp67-wevis-f0-v1'


def load_bank(tr,va):
    cfg=read(DIR/'config.json');complete=read(DIR/'complete.json')
    assert cfg['split']==sha(SPLIT) and set(cfg['fit'])<=set(tr)
    assert complete['config']==sha(DIR/'config.json') and complete['pca']==sha(DIR/'pca.pt')
    order=[(n,False) for n in tr+va]+[(n,True) for n in tr]
    index={};bank=[]
    for f in complete['parts']:
        x=torch.load(DIR/f,map_location='cpu',weights_only=True)
        i=len(index);rows=[(n,x['flip']) for n in x['names']];end=i+len(rows)
        assert rows==order[i:end]
        if not bank:bank=[torch.empty((len(order),*v.shape[1:]),dtype=torch.int8,device='cuda') for v in x['tensors']]
        for dst,v in zip(bank,x['tensors'],strict=True):dst[i:end].copy_(v)
        index.update((r,i+j) for j,r in enumerate(rows))
    assert len(index)==len(order)==3600
    return bank,index


def batch(bank,index,rows):
    ids=torch.tensor([index[r] for r in rows],device='cuda')
    return [v.index_select(0,ids) for v in bank]


@torch.inference_mode()
def validate(arms,bank,index,va,bs):
    pred={k:{} for k in arms}
    for j in range(0,len(va),bs):
        ns=va[j:j+bs];x=batch(bank,index,[(n,False) for n in ns])
        for k,a in arms.items():
            with torch.autocast('cuda',dtype=torch.bfloat16):out=a.ema(x)
            pred[k].update(zip(ns,a.ema.detect(out),strict=True))
    return pred


def run(a):
    torch.set_num_threads(3);torch.manual_seed(a.seed)
    _,tr,va=split();tr=sorted(tr);va=sorted(va);g=truth();assert set(va)==set(g)
    bank,index=load_bank(tr,va)
    fit=read(CACHE/'fit.json');assert set(fit['images'])==set(tr) and fit['split_sha256']==sha(SPLIT)
    labels={}
    for n,r in fit['images'].items():
        z=np.unique(np.asarray(r['labels']).reshape(-1,5),axis=0);labels[n,False]=z.tolist()
        z[:,1]=1-z[:,1];labels[n,True]=z.tolist()
    prior=transfer(read(BUILD/'fold0/two400.json'),read(DEST/'cp37-two400.json'))
    assert abs(map_on(prior,g,va)['map50_95']-.571102)<1e-6
    missing=~cover(prior,g);print('CP55 uncovered',missing.sum(0).tolist(),flush=True)
    cfg=dict(epochs=a.epochs,batch=a.batch,seed=a.seed,lr=a.lr,split=sha(SPLIT),features=sha(DIR/'complete.json'),
             code={n:sha(Path(__file__).with_name(n+'.py')) for n in ['cp67_model','train_cp67','cp63_dense','train_cp63']})
    arms={}
    for k in BRANCHES:
        torch.manual_seed(a.seed);arms[k]=Arm(TokenDetector(k).to('cuda',memory_format=torch.channels_last),a.lr)
    first=1
    if a.resume:
        state=torch.load(RUN/'last.pt',map_location='cpu',weights_only=True);assert state['config']==cfg
        first=state['epoch']+1
        for k,m in arms.items():
            prev=state[k];m.net.load_state_dict(prev['net']);m.ema.load_state_dict(prev['ema']);m.opt.load_state_dict(prev['opt'])
            m.best=prev['best'];m.epoch=prev['best_epoch']
        del state
    else:
        RUN.mkdir(exist_ok=False);dump(RUN/'config.json',cfg)
    assert len(tr)%a.batch==0;steps=len(tr)//a.batch
    for e in range(first,a.epochs+1):
        rng=np.random.default_rng(a.seed+e);torch.manual_seed(a.seed+e)
        order=[(n,bool((i+e)%2)) for i,n in enumerate(tr)];rng.shuffle(order)
        start=time.time();sums={k:torch.zeros(3,device='cuda') for k in arms}
        for i in range(1,steps+1):
            rows=order[(i-1)*a.batch:i*a.batch];x=batch(bank,index,rows)
            gt=torch.tensor([[j,*z] for j,r in enumerate(rows) for z in labels[r]],device='cuda',dtype=torch.float32).reshape(-1,6)
            step=(e-1)*steps+i;lr=a.lr*schedule(step,a.epochs*steps)
            seed=torch.cuda.get_rng_state()
            for k,m in arms.items():
                torch.cuda.set_rng_state(seed);sums[k]+=m.train_step(x,gt,step,lr)
            if i in (1,5,steps) or i%10==0:
                stats={k:(v/i).tolist() for k,v in sums.items()};sec=time.time()-start
                rec=dict(epoch=e,phase='train',update=i,total=steps,seconds=sec,ips=i*a.batch/sec,
                         peak_mib=round(torch.cuda.max_memory_allocated()/2**20),stats=stats)
                dump(RUN/'state.json',rec)
                if i in (1,5,steps) or i%50==0:print('train',e,i,steps,round(sec,2),rec['peak_mib'],flush=True)
        dump(RUN/'state.json',dict(rec,phase='validate'))
        pred=validate(arms,bank,index,va,a.batch);state=dict(config=cfg,epoch=e);results={}
        for k,m in arms.items():
            p=pred[k];assert set(p)==set(g);measure=map_on(p,g,va);score=measure['map50_95']
            hits=cover({n:v[:10] for n,v in p.items()},g)&missing
            measure['new_top10']=hits.sum(0).tolist();results[k]=measure
            if score>m.best:
                m.best=score;m.epoch=e
                save(RUN/(k+'-best.pt'),dict(config=cfg,epoch=e,ema=m.ema.state_dict(),branch=k))
            state[k]=dict(net=m.net.state_dict(),ema=m.ema.state_dict(),opt=m.opt.state_dict(),best=m.best,best_epoch=m.epoch)
            dump(RUN/f'{k}-e{e}.json',p);print('VAL',e,k,round(score,6),measure['new_top10'],flush=True)
        save(RUN/'last.pt',state);dump(RUN/f'metrics{e}.json',dict(epoch=e,seconds=time.time()-start,results=results))
        stop=e>=10 and all(e-m.epoch>=4 for m in arms.values())
        phase='stopped' if stop else ('done' if e==a.epochs else 'saved')
        dump(RUN/'state.json',dict(rec,phase=phase,best={k:[m.epoch,m.best] for k,m in arms.items()}))
        if stop:break

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--epochs',type=int,default=20);p.add_argument('--batch',type=int,default=16)
    p.add_argument('--lr',type=float,default=.0015);p.add_argument('--seed',type=int,default=6719);p.add_argument('--resume',action='store_true');run(p.parse_args())
