"""Train the WeVis post-fusion boundary model on the clean Fold 0 complement."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import math
import os
import time
import random
import copy
import numpy as np
import torch
from cp22_refiner import Boundary, Samples, loss_fn, paired_iou, corners
from cp22_data import BUILD, SPLIT, dump, sha


def step(model, optimizer, data, device):
    images,labels,y=[torch.as_tensor(x,device=device) for x in data]
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        pred=model(images,labels,augment=True)
    loss=loss_fn(model,pred,y)
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
    optimizer.step()
    return float(loss.detach()),float(norm),float((pred[0].detach()-y).abs().mean())


def components(a):
    if getattr(a,'architecture',None)=='precise25':
        from cp25_precise import Precise, PreciseSamples
        return Precise, PreciseSamples
    return Boundary, Samples


def init(a):
    torch.set_num_threads(4)
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    np.random.seed(a.seed)
    if not torch.cuda.is_available(): raise SystemExit('CUDA required')
    torch.set_float32_matmul_precision('high')
    Network, Dataset=components(a)
    model=Network(a.side,pretrained=True,sensors=not a.rgb).to(device='cuda',memory_format=torch.channels_last)
    groups=[{'params':list(model.body.parameters()),'lr':a.lr*.16},
            {'params':[p for n,p in model.named_parameters() if not n.startswith('body.')],'lr':a.lr}]
    opt=torch.optim.AdamW(groups,lr=a.lr,weight_decay=.012,fused=True)
    ds=Dataset('fit',a.side,precision=a.precision)
    print(f'PID {os.getpid()} {torch.cuda.get_device_name()} | training {len(ds.keys)} images, {len(ds.targets)} unique annotations, {sum(p.numel() for p in model.parameters()):,} parameters',flush=True)
    return model,opt,ds


def smoke(a):
    start=time.time()
    model,opt,ds=init(a)
    rng=np.random.default_rng(a.seed)
    batch=ds.augmented(rng.choice(len(ds.targets),a.batch,replace=False),a.seed)
    print('batch',batch[0].shape,flush=True)
    stats=[]
    for i in range(5):
        stats.append(step(model,opt,batch,'cuda'))
        print(i+1,stats[-1],flush=True)
    if not np.isfinite(stats).all() or min(x[1] for x in stats)<=0: raise ValueError(stats)
    model.eval()
    restored=components(a)[0](a.side,pretrained=False,sensors=not a.rgb).to(device='cuda',memory_format=torch.channels_last).eval()
    restored.load_state_dict(model.state_dict(),strict=True)
    x,y=[torch.as_tensor(v[:8],device='cuda') for v in batch[:2]]
    with torch.inference_mode():
        delta=(model(x,y)[0]-restored(x,y)[0]).abs().max().item()
    assert delta<1e-5
    info=dict(args=vars(a),stats=stats,peak_mib=torch.cuda.max_memory_allocated()/2**20,seconds=time.time()-start,reload_error=delta)
    dump(BUILD/(a.name+'-smoke.json'),info)
    print(info,flush=True)


def parse():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--name',default='boundary-r18-v1')
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--side',type=int,default=128)
    p.add_argument('--epochs',type=int,default=24)
    p.add_argument('--seed',type=int,default=2201)
    p.add_argument('--batch',type=int,default=96)
    p.add_argument('--lr',type=float,default=.0012)
    p.add_argument('--precision',action='store_true')
    p.add_argument('--rgb',action='store_true')
    p.add_argument('--resume',action='store_true')
    return p.parse_args()




def consistency_batch(side):
    val=Samples('holdout',side)
    rows,_,gt=val.perturb(np.arange(len(val.targets)),np.random.default_rng(2512),sigma=.85)
    images=val.render(rows)
    val.pool.shutdown()
    return images,rows,gt


@torch.inference_mode()
def consistency(model, data, batch):
    images,rows,gt=data
    outputs=[]
    for i in range(0,len(rows),batch):
        x=torch.as_tensor(images[i:i+batch],device='cuda')
        c=torch.as_tensor(rows[i:i+batch,1],device='cuda',dtype=torch.long)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            out=model(x,c)
        outputs.append(out[0].cpu().numpy())
    delta=np.concatenate(outputs)
    box=corners(rows[:,2:6])
    refined=np.clip(box+np.tile(rows[:,4:6],(1,2))*delta,0,1)
    result={}
    for key,b in [('in',box),('out',refined)]:
        iou=paired_iou(b,gt)
        result[key]=dict(mean_iou=float(iou.mean()),at75=int((iou>=.75).sum()),at90=int((iou>=.90).sum()),n=len(rows))
    return result


def atomic_save(path,obj):
    temp=path.with_suffix('.tmp')
    torch.save(obj,temp)
    temp.replace(path)


def train(a):
    out=BUILD/a.name
    out.mkdir(parents=True,exist_ok=a.resume)
    model,opt,ds=init(a)
    ema=copy.deepcopy(model).eval().requires_grad_(False)
    n=len(ds.targets)//a.batch
    rates=[g['lr'] for g in opt.param_groups]
    live=[(e,p) for e,p in zip(ema.parameters(),model.parameters(),strict=True) if p.requires_grad]
    ema_params,fit_params=map(list,zip(*live))
    start=1
    args=dict(vars(a),split_sha256=sha(SPLIT),labels='fit',unique_objects=len(ds.targets),
              salt='cp22-v1',steps_per_epoch=n)
    if a.resume:
        saved=torch.load(out/'last.pt',map_location='cpu',weights_only=True)
        for key,val in args.items():
            if key!='resume' and saved['args'].get(key,False if key=='precision' else None)!=val: raise ValueError(key)
        for key,obj in [('model',model),('ema',ema),('optimizer',opt)]:
            obj.load_state_dict(saved[key])
        start=saved['epoch']+1
        torch.cuda.set_rng_state(saved['cuda_rng'])
        torch.set_rng_state(saved['cpu_rng'])
        del saved
    dump(out/'config.json',args)
    print(json.dumps(args),flush=True)
    check=consistency_batch(a.side)
    print('Built fixed jitter diagnostic. Does not estimate detector AP.',flush=True)
    begin=time.time()
    with ThreadPoolExecutor(max_workers=2) as producer:
        for epoch in range(start,a.epochs+1):
            t=time.time()
            rng=np.random.default_rng(a.seed+epoch)
            # Shuffle images, then mix nearby groups of 12 batches to limit random file I/O.
            ids=np.argsort(rng.permutation(len(ds.keys))[ds.targets[:,0].astype(int)],kind='stable')
            for k in range(0,len(ids),a.batch*12):rng.shuffle(ids[k:k+a.batch*12])
            batches=ids[:n*a.batch].reshape(n,a.batch)
            futures={}
            def push(j):
                if j<n: futures[j]=producer.submit(ds.augmented,batches[j],a.seed+epoch*10000+j)
            for j in range(3): push(j)
            stats=[]
            for j in range(n):
                data=futures.pop(j).result()
                push(j+3)
                k=(epoch-1)*n+j+1
                factor=min(1.,.03+.97*k/n)*(.04+.48*(1+math.cos(math.pi*max(0,k-n)/max(1,(a.epochs-1)*n))))
                for group,lr in zip(opt.param_groups,rates):group['lr']=lr*factor
                stats.append(step(model,opt,data,'cuda'))
                with torch.no_grad():
                    mix=max(.016,2/(k+1))
                    torch._foreach_lerp_(ema_params,fit_params,mix)
                    for eb,mb in zip(ema.buffers(),model.buffers()):
                        if eb.is_floating_point(): eb.lerp_(mb,mix)
                        else: eb.copy_(mb)
                if (j+1)%40==0 or j==0:
                    print(f'epoch {epoch}/{a.epochs} step {j+1}/{n} loss={stats[-1][0]:.4f} mae={stats[-1][2]:.5f} time={time.time()-t:.1f}s',flush=True)
            qc=consistency(ema,check,a.batch)
            recap=dict(epoch=epoch,steps=k,seconds=time.time()-t,elapsed=time.time()-begin,peak_mib=torch.cuda.max_memory_allocated()/2**20,
                       loss=np.mean(stats,axis=0)[0].item(),mae=np.mean(stats,axis=0)[2].item(),jitter=qc)
            snapshot=dict(args=args,epoch=epoch,ema=ema.state_dict())
            atomic_save(out/'last.pt',dict(**snapshot,model=model.state_dict(),optimizer=opt.state_dict(),cuda_rng=torch.cuda.get_rng_state(),cpu_rng=torch.get_rng_state()))
            if epoch in (1,4,8,12,16,20,a.epochs):atomic_save(out/f'ema{epoch:02}.pt',snapshot)
            with (out/'epochs.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(recap)+'\n')
            dump(out/'state.json',recap)
            print(json.dumps(recap),flush=True)
    ds.pool.shutdown()
    print('DONE',out,flush=True)


if __name__=='__main__':
    args=parse()
    if args.smoke: smoke(args)
    else: train(args)
