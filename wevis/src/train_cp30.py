"""Train H2-DETR on the 1,600 training images from the WeVis split."""
from __future__ import annotations
import argparse,copy,json,math,random,time
import torch
import numpy as np
from torch import nn
from cp22_data import BUILD,SPLIT,sha,dump
from cp30_data import Data
from cp30_h2 import create,Hybrid,predict,HASHES
from metrics import evaluate_map
from train_cp22 import atomic_save


def optimizer(net,a):
    groups={}
    for name,p in net.named_parameters():
        if not p.requires_grad or not p.is_floating_point():continue
        if name.startswith('sensor.'):lr=a.sensor
        elif name.startswith('net.backbone.backbone.'):lr=a.backbone
        elif 'score_head' in name or 'denoising_class' in name:lr=a.head
        else:lr=a.lr
        wd=0. if p.ndim<=1 else .000125
        groups.setdefault((lr,wd),[]).append(p)
    return torch.optim.AdamW([dict(params=params,lr=k[0],base=k[0],weight_decay=k[1]) for k,params in groups.items()],fused=True)


@torch.no_grad()
def smooth(ema,model,step):
    alpha=max(.009,2/(step+1))
    pairs=[(p,q.detach()) for p,q in zip(ema.parameters(),model.parameters()) if p.is_floating_point()]
    old_params,new_params=zip(*pairs)
    torch._foreach_lerp_(old_params,new_params,alpha)
    for old,new in zip(ema.buffers(),model.buffers()):
        if old.is_floating_point():old.lerp_(new,max(.025,alpha))
        else:old.copy_(new)


def train(a):
    out=BUILD/a.name
    if a.resume:
        assert (out/'last.pt').is_file()
    else:out.mkdir(exist_ok=False)
    assert (1600+a.extra)%(a.batch*a.accum)==0
    assert a.width%32==a.height%32==0
    start=time.time();torch.set_num_threads(3);torch.set_float32_matmul_precision('high')
    torch.manual_seed(a.seed);np.random.seed(a.seed);random.seed(a.seed)
    data=Data(a.fold);net,loss_fn=create(a.model,pretrain=not a.resume,queries=a.queries,dn=a.dn)
    loss_fn.cuda();net=Hybrid(net,tri=not a.rgb).to(device='cuda',memory_format=torch.channels_last)
    ema=copy.deepcopy(net).eval().requires_grad_(False)
    opt=optimizer(net,a)
    config={k:v for k,v in vars(a).items() if k!='resume'}
    config.update(split_sha=sha(SPLIT),weight_sha=HASHES[a.model],torch_version=str(torch.__version__))
    start_epoch=1;best=-1.;step=0
    if a.resume:
        s=torch.load(out/'last.pt',map_location='cpu',weights_only=True)
        if s['config']!=config:raise ValueError('Training config or inputs changed')
        net.load_state_dict(s['train']);ema.load_state_dict(s['net']);opt.load_state_dict(s['opt'])
        step=s['step'];start_epoch=s['epoch']+1;best=s['best'];del s
    else:dump(out/'config.json',config)
    n=(1600+a.extra)//(a.batch*a.accum)
    print('start',config,'updates/epoch',n,'params',sum(p.numel() for p in net.parameters()),flush=True)
    for e in range(start_epoch,a.epochs+1):
        stamp=time.time();net.train();opt.zero_grad(set_to_none=True)
        seed=a.seed+314*e;torch.manual_seed(seed)
        strong=e<=a.epochs-a.close
        ids=data.epoch(seed,a.extra)
        batches=data.batches(ids,a.batch,a.height,a.width,seed,crop=(a.crop if strong else a.crop*.35))
        avg=torch.zeros(2,device='cuda');k=0
        for t,(_,x,targets) in enumerate(batches,1):
            with torch.autocast('cuda',dtype=torch.bfloat16):
                pred=net(x,targets,1. if strong else .35)
            # Matching and distribution losses run outside autocast.
            terms=loss_fn(pred,targets)
            loss=sum(terms.values())/a.accum
            loss.backward();avg[0]+=loss.detach()
            del pred,terms,loss
            if t%a.accum:continue
            k+=1;step+=1
            norm=nn.utils.clip_grad_norm_(net.parameters(),a.clip,error_if_nonfinite=True)
            avg[1]+=norm
            dec_start=a.epochs*.18*n
            fraction=max(0.,(step-dec_start)/(a.epochs*n-dec_start))
            rate=(.12+.88*.5*(1+math.cos(math.pi*fraction)))*min(.08+.92*step/a.warm,1.)
            for g in opt.param_groups:g['lr']=g['base']*rate
            opt.step();opt.zero_grad(set_to_none=True);smooth(ema,net,step)
            if k in (1,n) or k%20==0:
                tt=time.time()-stamp
                cur=dict(epoch=e,update=k,total=n,loss=float(avg[0]/k),grad=float(avg[1]/k),lr_scale=rate,
                         elapsed=tt,ips=k*a.batch*a.accum/tt,peak_mib=round(torch.cuda.max_memory_allocated()/2**20))
                dump(out/'state.json',cur)
                print('TRAIN',e,k,n,*(round(x,3) for x in list(cur.values())[3:]),flush=True)
        assert k==n
        pred=predict(ema,data.batches(data.va,a.batch,a.height,a.width))
        assert sorted(pred)==data.va
        report=evaluate_map([pred[n] for n in data.va],[data.gt[n] for n in data.va])
        report.update(epoch=e,step=step,time=time.time()-stamp,elapsed=time.time()-start,train=cur)
        score=report['map50_95'];prev=best;best=max(best,score)
        state=dict(epoch=e,step=step,config=config,net=ema.state_dict(),best=best)
        if score>prev:atomic_save(out/'best.pt',state)
        # A standalone winner can differ from the best ensemble member.
        atomic_save(out/f'e{e}.pt',state)
        atomic_save(out/'last.pt',dict(**state,train=net.state_dict(),opt=opt.state_dict()))
        dump(out/f'val{e}.json',pred);dump(out/f'metrics{e}.json',report)
        with (out/'metrics.jsonl').open('a',encoding='utf8') as stream:stream.write(json.dumps(report)+'\n')
        print('VAL',e,*(round(report[n],5) for n in ('map50_95','map50','map75','time','elapsed')),
              [round(x['ap'],4) for x in report['per_class'].values()],flush=True)
    data.close();print('DONE',best,flush=True)


def parser():
    cli=argparse.ArgumentParser()
    cli.add_argument('--name',required=True);cli.add_argument('--model',choices=['m','l'],default='l')
    cli.add_argument('--fold',type=int,default=0);cli.add_argument('--seed',type=int,default=3030)
    cli.add_argument('--epochs',type=int,default=24);cli.add_argument('--close',type=int,default=5)
    cli.add_argument('--batch',type=int,default=4);cli.add_argument('--accum',type=int,default=2)
    cli.add_argument('--height',type=int,default=704);cli.add_argument('--width',type=int,default=1152)
    cli.add_argument('--crop',type=float,default=.42);cli.add_argument('--extra',type=int,default=128)
    cli.add_argument('--backbone',type=float,default=8e-6);cli.add_argument('--lr',type=float,default=8e-5)
    cli.add_argument('--sensor',type=float,default=4e-4);cli.add_argument('--head',type=float,default=2.5e-4)
    cli.add_argument('--warm',type=int,default=160);cli.add_argument('--clip',type=float,default=5.)
    cli.add_argument('--dn',type=int,default=100);cli.add_argument('--queries',type=int,default=300)
    cli.add_argument('--rgb',action='store_true');cli.add_argument('--resume',action='store_true')
    return cli


if __name__=='__main__':train(parser().parse_args())
