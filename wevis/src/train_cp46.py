"""Optimize CP46 on Train2000, checkpoint EMA models and evaluate real proposals."""
import argparse, math, copy, time, os
import numpy as np
import torch
from concurrent.futures import ThreadPoolExecutor
from cp46_detail import Detail,Sampler,BUILD,SPLIT,sha,dump,split,read


def save(path,state):
    tmp=path.with_suffix('.part');torch.save(state,tmp);tmp.replace(path)


def run(a):
    if a.memory:torch.cuda.set_per_process_memory_fraction(a.memory)
    torch.manual_seed(a.seed);torch.set_num_threads(3);torch.set_float32_matmul_precision('high')
    folder=BUILD/a.name;folder.mkdir(parents=True,exist_ok=True);start=time.time()
    args={k:v for k,v in vars(a).items() if k not in ('memory','resume','smoke','assess')};args.update(split=sha(SPLIT),net='detail46.v1')
    cfg=folder/'config.json'
    if cfg.exists():
        if not a.resume or read(cfg)!=args:raise ValueError('Existing or mismatched run: '+str(folder))
    else:dump(cfg,args)
    data=Sampler(a.side,a.fold);net=Detail(a.side).to(device='cuda',memory_format=torch.channels_last);ema=copy.deepcopy(net).eval().requires_grad_(False)
    print('PID',os.getpid(),'samples',len(data.rows),'images',len(data.names),'params',sum(p.numel() for p in net.parameters()),flush=True)
    opt=torch.optim.AdamW([dict(params=net.body.parameters(),base=a.lr*.19),dict(params=[v for k,v in net.named_parameters() if not k.startswith('body.')],base=a.lr)],lr=a.lr,weight_decay=.018,fused=True)
    groups=(len(data.rows)+a.extra)//a.batch;total=groups*a.epochs;start_ep=1
    if a.resume and (folder/'latest.pt').exists():
        state=torch.load(folder/'latest.pt',map_location='cpu',weights_only=True);assert state['config']==args
        net.load_state_dict(state['net']);ema.load_state_dict(state['ema']);opt.load_state_dict(state['opt']);start_ep=state['epoch']+1
        torch.cuda.set_rng_state(state['rng']);del state
    running=[p for p in ema.state_dict().values() if p.is_floating_point()];live=[p for p in net.state_dict().values() if p.is_floating_point()]
    with ThreadPoolExecutor(1) as pool:
        for epoch in range(start_ep,a.epochs+1):
            t0=time.time();rng=np.random.default_rng(a.seed*273+epoch);ids=data.schedule(rng,a.extra);seeds=rng.integers(2**31,size=groups)
            def submit(j):return pool.submit(data.batch,ids[j*a.batch:(j+1)*a.batch],int(seeds[j]))
            task=submit(0);avg=[]
            for j in range(groups):
                step=(epoch-1)*groups+j+1;batch=task.result()
                if j+1<groups:task=submit(j+1)
                x,c,wh,y=[torch.as_tensor(v,device='cuda') for v in batch]
                rate=min(1.,.08+step/180)*(.08+.92*(1.+math.cos(math.pi*step/total))*.5)
                for g in opt.param_groups:g['lr']=g['base']*rate
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):out=net(x,c,wh,True)
                loss,err=net.loss(*out,y);loss.backward();norm=torch.nn.utils.clip_grad_norm_(net.parameters(),4.,error_if_nonfinite=True);opt.step()
                with torch.no_grad():torch._foreach_lerp_(running,live,max(.009,2/(step+1)))
                avg.append(torch.stack([loss.detach(),err.detach(),norm.detach()]))
                if j in (0,9) or (j+1)%75==0 or j+1==groups:
                    loss,err,norm=torch.stack(avg).mean(0).tolist();avg=[]
                    stat=dict(epoch=epoch,epochs=a.epochs,step=step,steps=total,batch=j+1,batches=groups,loss=round(loss,5),err=round(err,5),grad=round(norm,4),seconds=round(time.time()-t0,1),elapsed=round(time.time()-start,1),peak=round(torch.cuda.max_memory_allocated()/2**20))
                    print('STEP',stat,flush=True);dump(folder/'state.json',stat)
                if a.smoke and j>=9:return
            record=dict(config=args,epoch=epoch,ema=ema.state_dict());save(folder/f'e{epoch}.pt',record)
            save(folder/'latest.pt',dict(**record,net=net.state_dict(),opt=opt.state_dict(),rng=torch.cuda.get_rng_state()))
            if epoch in a.assess and a.fold==0:
                from cp46_predict import quick
                with torch.inference_mode():quick(ema,folder,epoch,a.batch)
    print('complete',a.name,a.epochs,round(time.time()-start,1),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',default='cp46-detail-f0');p.add_argument('--side',type=int,default=160)
    p.add_argument('--seed',type=int,default=4611);p.add_argument('--fold',type=int,choices=(-1,0,1,2,3,4),default=0)
    p.add_argument('--epochs',type=int,default=16);p.add_argument('--batch',type=int,default=48);p.add_argument('--extra',type=int,default=2300)
    p.add_argument('--lr',type=float,default=.0016);p.add_argument('--memory',type=float);p.add_argument('--smoke',action='store_true');p.add_argument('--resume',action='store_true')
    p.add_argument('--assess',type=int,nargs='*',default=[2,4,8,12,16]);run(p.parse_args())
