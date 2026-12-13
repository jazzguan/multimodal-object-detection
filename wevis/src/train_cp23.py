"""Train a class/quality verifier over GT-derived crops. Only WeVis folds 1-4 fit parameters."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json, time, math, os
import numpy as np
import torch
from torch.nn import functional as F
from cp23_verifier import Verifier, VerifierSamples,PRETRAINED_SHA
from cp22_data import BUILD, SPLIT, sha, dump
from train_cp22 import atomic_save


def objectives(logits,y,iou,weight):
    log_cls=F.cross_entropy(logits[:,:13],y,reduction='none',label_smoothing=.015)
    # Uncertain crops are weak negatives, downweight examples near the foreground cutoff.
    valid=torch.where((iou>.20)&(iou<.55),.35,1.)
    cls=(log_cls*weight[y]*valid).mean()
    loc=(F.smooth_l1_loss(logits[:,13].sigmoid(),iou,beta=.07,reduction='none')*torch.where(y==12,.25,1.)).mean()
    return cls+loc*1.5


@torch.inference_mode()
def evaluate(model,cache,batch):
    model.eval()
    x,y,overlaps=cache
    logits=torch.cat([model(torch.as_tensor(x[i:i+batch],device='cuda')).cpu() for i in range(0,len(y),batch)])
    pred=logits[:,:13].argmax(dim=1).numpy()
    positive=y!=12
    prob=logits[:,:13].softmax(1).numpy()
    quality=logits[:,13].sigmoid().numpy()
    return dict(accuracy=float(np.mean(pred==y)),fg_acc=float(np.mean(pred[positive]==y[positive])),
                bg_acc=float(np.mean(pred[~positive]==12)),
                per_class=[float(np.mean(pred[y==i]==i)) if (y==i).any() else None for i in range(13)],
                ce=float(-np.log(prob[np.arange(len(y)),y]+1e-9).mean()),
                quality_r=float(np.corrcoef(quality[positive],overlaps[positive])[0,1]))


def train(a):
    out=BUILD/a.name
    out.mkdir(parents=True,exist_ok=a.resume)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    torch.manual_seed(a.seed)
    model=Verifier().cuda()
    ds=VerifierSamples('fit',a.side)
    val=VerifierSamples('holdout',a.side)
    cache=val.examples(np.arange(len(val.targets)),a.seed+72,False)
    val.pool.shutdown()
    del val
    params=[p for p in model.parameters() if p.requires_grad]
    weight=(np.bincount(ds.targets[:,1].astype(int))/1000.)**(-.28)
    weights=torch.tensor(np.r_[weight,.9],device='cuda',dtype=torch.float32)
    opt=torch.optim.AdamW(params,lr=.001,weight_decay=.022,fused=True)
    n=len(ds.targets)//a.batch
    cfg=dict(epochs=a.epochs,seed=a.seed,batch=a.batch,side=a.side,split_sha256=sha(SPLIT),source_sha256=PRETRAINED_SHA)
    start=1
    if a.resume:
        state=torch.load(out/'last.pt',weights_only=True,map_location='cpu')
        if cfg!=state['cfg']:raise ValueError('Config mismatch')
        restore=model.load_state_dict(state['head'],strict=False)
        assert not restore.unexpected_keys and all(k.startswith('encoder.') for k in restore.missing_keys)
        opt.load_state_dict(state['optimizer'])
        start=state['epoch']+1
        torch.cuda.set_rng_state(state['cuda_rng'])
    dump(out/'config.json',cfg)
    print('pid',os.getpid(),'fit',len(ds.targets),'trainable',sum(p.numel() for p in params),cfg,flush=True)
    begin=time.time()
    with ThreadPoolExecutor(max_workers=2) as pool:
        for epoch in range(start,a.epochs+1):
            rng=np.random.default_rng(a.seed+epoch)
            t=time.time()
            model.train()
            ids=np.argsort(rng.permutation(len(ds.keys))[ds.targets[:,0].astype(int)],kind='stable')
            for i in range(0,len(ids),a.batch*16):rng.shuffle(ids[i:i+a.batch*16])
            batches=ids[:n*a.batch].reshape(n,a.batch)
            pending={}
            def push(i):
                if i<n: pending[i]=pool.submit(ds.examples,batches[i],a.seed+epoch*1000+i)
            for j in range(3):push(j)
            losses=[]
            for j in range(n):
                x,y,iou=[torch.as_tensor(b,device='cuda') for b in pending.pop(j).result()]
                push(j+3)
                step=(epoch-1)*n+j+1
                opt.param_groups[0]['lr']=a.lr*min(1,step/100)*(.06+.47*(1+math.cos(math.pi*step/(a.epochs*n))))
                opt.zero_grad(set_to_none=True)
                loss=objectives(model(x),y,iou,weights)
                loss.backward()
                grad=torch.nn.utils.clip_grad_norm_(params,max_norm=4,error_if_nonfinite=True)
                opt.step()
                losses.append(float(loss.detach()))
                if (j+1)%80==0 or j==0:print(f'{epoch}/{a.epochs} step {j+1}/{n} loss={losses[-1]:.4f} grad={grad:.3f} seconds={time.time()-t:.1f}',flush=True)
            stats=evaluate(model,cache,a.batch)
            stats.update(loss=float(np.mean(losses)),epoch=epoch,elapsed=time.time()-begin,seconds=time.time()-t,peak_mib=torch.cuda.max_memory_allocated()/2**20)
            snap=dict(cfg=cfg,epoch=epoch,head={k:v for k,v in model.state_dict().items() if not k.startswith('encoder.')})
            atomic_save(out/'last.pt',dict(**snap,optimizer=opt.state_dict(),cuda_rng=torch.cuda.get_rng_state()))
            if epoch in (1,4,8,12,a.epochs):atomic_save(out/f'head{epoch:02}.pt',snap)
            with (out/'epochs.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(stats)+'\n')
            dump(out/'state.json',stats)
            print(json.dumps(stats),flush=True)
    ds.pool.shutdown()
    print('DONE',out,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name',default='verify-dino-v1')
    parser.add_argument('--epochs',type=int,default=16)
    parser.add_argument('--lr',type=float,default=.001)
    parser.add_argument('--seed',type=int,default=2301)
    parser.add_argument('--side',type=int,default=192)
    parser.add_argument('--batch',type=int,default=48)
    parser.add_argument('--resume',action='store_true')
    train(parser.parse_args())
