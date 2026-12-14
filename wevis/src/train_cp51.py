"""Gate before training, EMA, real holdout and restart for CP51."""
import argparse,copy,time,os,sys,math,random
from cp51_bridge import *
from cp22_data import dump
from train_cp22 import atomic_save
from pool_metrics import map_on


@torch.no_grad()
def parity(net,data):
    net.eval();ids=data.va if data.va else data.tr
    for names,x,v,_ in data.batches([ids[0],ids[-1],ids[len(ids)//2],ids[1]],2):
        with torch.autocast('cuda',dtype=torch.bfloat16):a=net.base(x);b=net(x,v)
        for k in ['pred_logits','pred_boxes']:
            assert torch.equal(a[k],b[k]),(names,k,(a[k]-b[k]).abs().max().item())
    print('PASS zero bridge = original H2 (4 images, all logits/boxes)',flush=True)


@torch.no_grad()
def evaluate(net,data,batch=4,flip=False,w=1152,h=704):
    net.eval();p={}
    for names,x,v,_ in data.batches(data.va,batch,flip=flip,w=w,h=h):
        with torch.autocast('cuda',dtype=torch.bfloat16):out=net(x,v)
        p.update(zip(names,decode(out,flip),strict=True))
    assert set(p)==set(data.va);return p


def run(a):
    torch.set_num_threads(3);torch.set_float32_matmul_precision('high');torch.manual_seed(a.seed)
    torch.cuda.set_per_process_memory_fraction(.89);start=time.time();net,loss=make(a.init);data=Samples();parity(net,data)
    root=D/a.name;root.mkdir(exist_ok=True);opts={k:v for k,v in vars(a).items() if k!='resume'}
    cfg=dict(**opts,split=sha(SPLIT),basis=sha(D/'fold0-basis.pt'),init_sha=sha(H2/f'e{a.init}.pt'),bridge=sha(Path(__file__).with_name('cp51_bridge.py')))
    net.train();ema=copy.deepcopy(net.bridge).eval().requires_grad_(False);opt=torch.optim.AdamW(net.bridge.parameters(),lr=a.lr,weight_decay=.035,fused=True)
    first=1;start_step=0;best=-1
    if a.resume:
        s=torch.load(root/'last.pt',map_location='cpu',weights_only=True);assert cfg==s['config'];first=s['epoch']+1;start_step=s['step'];best=s['best']
        ema.load_state_dict(s['ema']);net.bridge.load_state_dict(s['live']);opt.load_state_dict(s['opt']);del s
    elif (root/'config.json').exists():raise RuntimeError('Refusing to overwrite another run')
    else:dump(root/'config.json',cfg)
    print('Started',os.getpid(),'base',a.init,'parameters',sum(t.numel() for t in net.bridge.parameters()),'epochs',a.epochs,'batch',a.batch,flush=True)
    n=len(data.tr)//a.batch;assert n*a.batch==len(data.tr);step=start_step;ps=[p for p in ema.parameters()];live=[p.detach() for p in net.bridge.parameters()]
    for e in range(first,a.epochs+1):
        t0=time.time();net.train();rng=random.Random(a.seed+e);ids=data.tr.copy();rng.shuffle(ids);torch.manual_seed(a.seed+e);tracker=[]
        for j,(_,x,v,y) in enumerate(data.batches(ids,a.batch,a.seed+e*773),1):
            step+=1;ratio=step/(a.epochs*n);lr=a.lr*min(1,.10+step/70)*(.1+.9*.5*(1+math.cos(math.pi*ratio)))
            opt.param_groups[0]['lr']=lr;opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):z=net(x,v,y)
            L=sum(loss(z,y).values());L.backward();norm=nn.utils.clip_grad_norm_(net.bridge.parameters(),3.,error_if_nonfinite=True)
            if j==1:
                assert norm>0 and all(t.grad is None for t in net.base.parameters())
            opt.step();torch._foreach_lerp_(ps,live,max(.026,2/(step+1)));tracker.append(torch.stack([L.detach(),norm.detach()]));del z,L
            if j==1 or j%40==0 or j==n:
                loss1,grad=torch.stack(tracker).mean(0).tolist();tracker=[];dt=time.time()-t0
                stat=dict(epoch=e,epochs=a.epochs,batch=j,batches=n,step=step,loss=round(loss1,4),grad=round(grad,4),seconds=round(dt,1),ips=round(j*a.batch/dt,2),peak=round(torch.cuda.max_memory_allocated()/2**20))
                dump(root/'state.json',stat);print('TRAIN',stat,flush=True)
        base=net.bridge;net.bridge=ema;pred=evaluate(net,data,batch=4);net.bridge=base
        met=map_on(pred,data.gt,data.va);met.update(epoch=e,step=step,time=time.time()-t0,elapsed=time.time()-start);dump(root/f'val{e}.json',pred);dump(root/f'metrics{e}.json',met)
        prev=best;best=max(best,met['map50_95']);ck=dict(epoch=e,step=step,config=cfg,ema=ema.state_dict(),best=best);atomic_save(root/f'e{e}.pt',ck)
        atomic_save(root/'last.pt',dict(**ck,live=base.state_dict(),opt=opt.state_dict()))
        print('VAL',e,*[round(met[k],6) for k in ['map50_95','map50','map75','time']],flush=True)
    data.pool.shutdown();print('DONE',best,time.time()-start,flush=True)

if __name__=='__main__':
    from pathlib import Path
    p=argparse.ArgumentParser();p.add_argument('--name',default='wevis-h2-f0-v1');p.add_argument('--seed',type=int,default=5107);p.add_argument('--init',type=int,default=19);p.add_argument('--lr',type=float,default=.00085);p.add_argument('--epochs',type=int,default=5);p.add_argument('--batch',type=int,default=8);p.add_argument('--resume',action='store_true');run(p.parse_args())
