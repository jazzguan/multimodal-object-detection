"""Paired training of two dense detectors, with identical ordering and starting head."""
from concurrent.futures import ThreadPoolExecutor
import argparse,copy,math,time
from cp63_cache import np,torch,DIR,CACHE,BUILD,SPLIT,sha,split,dump,read,Path
from cp63_swin import DIR as SWIN
from cp63_dense import Detector
from cp45_panels import truth,DEST
from cp55_route import transfer
from cp51_eval import cover
from cp30_fusion import merge
from pool_metrics import map_on

BANKS={'conv':DIR,'swin':SWIN}

def load(names,kind):
    items=[torch.load(BANKS[kind]/(n+'.pt'),map_location='cpu',weights_only=True,mmap=True) for n in names]
    return {k:torch.stack([r[k] for r in items]).pin_memory() for k in items[0]}

def streams(names,bs,keys):
    batches=[names[j:j+bs] for j in range(0,len(names),bs)]
    with ThreadPoolExecutor(max_workers=3) as workers:
        tasks={}
        for i,group in enumerate(batches):
            for j in range(i,min(i+2,len(batches))):
                if j not in tasks:tasks[j]={k:workers.submit(load,batches[j],k) for k in keys}
            yield group,tasks.pop(i)

def gpu(task):return {k:v.cuda(non_blocking=True) for k,v in task.result().items()}

def schedule(t,total):
    warm=min(220,total//8)
    if t<warm:return .04+.96*t/warm
    return .055+.945*.5*(1+math.cos(math.pi*(t-warm)/(total-warm)))

class Arm:
    def __init__(self,prototype,lr):
        self.net=copy.deepcopy(prototype).train()
        self.ema=copy.deepcopy(prototype).requires_grad_(False).eval()
        self.opt=torch.optim.AdamW(self.net.parameters(),lr=lr,weight_decay=.025,fused=True)
        self.best=-1.;self.epoch=0

    def train_step(self,batch,gt,step,lr):
        self.opt.zero_grad(set_to_none=True);self.opt.param_groups[0]['lr']=lr
        with torch.autocast('cuda',dtype=torch.bfloat16):outputs=self.net(batch)
        loss,stats=self.net.loss(outputs,gt);loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(),6,error_if_nonfinite=True)
        self.opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(self.ema.parameters()),list(self.net.parameters()),max(.027,3/(step+3)))
        return stats

@torch.inference_mode()
def validate(arms,va,bs):
    allpred={k:{} for k in arms}
    for names,tasks in streams(va,bs,arms):
        for k,m in arms.items():
            with torch.autocast('cuda',dtype=torch.bfloat16):p=m.ema(gpu(tasks[k]))
            allpred[k].update(zip(names,m.ema.detect(p),strict=True))
    return allpred

def references(g):
    out={}
    for tag in ('two400','three53'):
        p=read(BUILD/'fold0'/(tag+'.json'));r=transfer(p,read(DEST/f'cp37-{tag}.json'))
        for key,boxes in [('original',p),('cp55',r)]:
            out[tag+'-'+key]=(boxes,cover(boxes,g),map_on(boxes,g,sorted(boxes)))
    return out

def assess(p,g,refs):
    assert set(p)==set(g)
    m=map_on(p,g,sorted(p));m['combined']={}
    for tag,(base,bhits,bm) in refs.items():
        names=sorted(base);extra=cover({n:p[n] for n in names},g)
        pred=merge(base,p,weight=.25,confidence=.2,add=.18)
        a=map_on(pred,g,names);ahits=cover(pred,g)
        common=(0,2,3,4,5,6,8,9)
        m['combined'][tag]=dict(ap=a['map50_95'],delta=a['map50_95']-bm['map50_95'],
            common=float(np.mean([a['per_class'][c]['ap']-bm['per_class'][c]['ap'] for c in common])),
            extra=(extra&~bhits).sum(0).tolist(),net=(ahits.sum(0)-bhits.sum(0)).tolist())
    return m

def save(path,data):
    tmp=path.with_suffix('.tmp');torch.save(data,tmp);tmp.replace(path)

def run(a):
    torch.set_num_threads(3);torch.manual_seed(a.seed)
    _,tr,va=split();tr=sorted(tr);va=sorted(va);g=truth();refs=references(g)
    fit=read(CACHE/'fit.json');assert fit['split_sha256']==sha(SPLIT) and set(fit['images'])==set(tr)
    labels={n:np.unique(np.array(item['labels']).reshape(-1,5),axis=0).tolist() for n,item in fit['images'].items()}
    folder=BUILD/a.name;folder.mkdir(exist_ok=a.resume)
    cfg=dict(epochs=a.epochs,batch=a.batch,seed=a.seed,lr=a.lr,split=sha(SPLIT),model=sha(Path(__file__).with_name('cp63_dense.py')),train=sha(__file__),banks={})
    for k,d in BANKS.items():
        v=read(d/'complete.json');assert v==read(d/'config.json') and v['split']==sha(SPLIT)
        cfg['banks'][k]=v
    if a.resume:assert cfg==read(folder/'config.json')
    else:dump(folder/'config.json',cfg)
    model=Detector().to('cuda',memory_format=torch.channels_last)
    arms={k:Arm(model,a.lr) for k in BANKS};first=1
    if a.resume:
        state=torch.load(folder/'last.pt',map_location='cpu',weights_only=True);first=state['epoch']+1
        assert state['config']==cfg
        for k,m in arms.items():
            r=state[k];m.net.load_state_dict(r['net']);m.ema.load_state_dict(r['ema']);m.opt.load_state_dict(r['opt']);m.best=r['best'];m.epoch=r['best_epoch']
    extra=128;steps=math.ceil((len(tr)+extra)/a.batch)
    counts=np.bincount([int(r[0]) for n in tr for r in labels[n]],minlength=12)
    weights=np.array([max([1.]+[(max(counts)/counts[int(r[0])])**.5 for r in labels[n]]) for n in tr]);weights/=weights.sum()
    for ep in range(first,a.epochs+1):
        rng=np.random.default_rng(a.seed+ep);torch.manual_seed(a.seed+ep)
        order=tr+rng.choice(tr,size=extra,p=weights).tolist();rng.shuffle(order)
        start=time.time();totals={k:torch.zeros(3,device='cuda') for k in arms}
        for i,(names,tasks) in enumerate(streams(order,a.batch,arms),1):
            gt=torch.tensor([[b,*r] for b,n in enumerate(names) for r in labels[n]],device='cuda',dtype=torch.float32).reshape(-1,6)
            step=(ep-1)*steps+i;lr=a.lr*schedule(step,a.epochs*steps)
            seed=torch.cuda.get_rng_state()
            for k,arm in arms.items():
                torch.cuda.set_rng_state(seed);totals[k]+=arm.train_step(gpu(tasks[k]),gt,step,lr)
            if i==1 or i%16==0 or i==steps:
                stats={k:(v/i).tolist() for k,v in totals.items()};sec=time.time()-start
                rec=dict(epoch=ep,epochs=a.epochs,batch=i,batches=steps,ips=min(i*a.batch,len(order))/sec,peak=round(torch.cuda.max_memory_allocated()/1048576),stats=stats,seconds=sec,phase='train')
                dump(folder/'state.json',rec)
                if i in (1,16,steps) or i%64==0:print(ep,i,steps,round(sec,1),rec['peak'],{k:np.round(v,3).tolist() for k,v in stats.items()},flush=True)
        dump(folder/'state.json',dict(rec,phase='validate'))
        pred=validate(arms,va,a.batch);state=dict(epoch=ep,config=cfg);results={}
        for k,arm in arms.items():
            measure=assess(pred[k],g,refs);results[k]=measure;score=measure['map50_95']
            if score>arm.best:
                arm.best=score;arm.epoch=ep
                save(folder/(k+'-best.pt'),dict(epoch=ep,config=cfg,ema=arm.ema.state_dict(),branch=k))
            state[k]=dict(net=arm.net.state_dict(),ema=arm.ema.state_dict(),opt=arm.opt.state_dict(),best=arm.best,best_epoch=arm.epoch)
            dump(folder/f'{k}-e{ep}.json',pred[k]);print('VAL',ep,k,round(score,6),{z:round(v['delta'],6) for z,v in measure['combined'].items()},flush=True)
        save(folder/'last.pt',state);dump(folder/f'metrics{ep}.json',dict(epoch=ep,seconds=time.time()-start,results=results))
        stop=ep>=6 and (all(ep-m.epoch>=4 for m in arms.values()) or max(m.best for m in arms.values())<.24)
        dump(folder/'state.json',dict(rec,phase='early stop' if stop else ('done' if ep==a.epochs else 'saved'),best={k:[m.epoch,m.best] for k,m in arms.items()}))
        if stop:break

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',default='cp63-pair-f0-v1');p.add_argument('--batch',type=int,default=8)
    p.add_argument('--epochs',type=int,default=18);p.add_argument('--seed',type=int,default=6317);p.add_argument('--lr',type=float,default=.0009);p.add_argument('--resume',action='store_true');run(p.parse_args())
