"""CP52: continue CP32 at native resolution with a supervised spatial adapter."""
import random,time,math,json,argparse,os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from cp52_model import Native,torch,nn,processor,labels,split,fetch,CONF,ROOT52,where,sha,SHA,BASE,BUILD,SPLIT,dump,np,target
from train_cp32 import save

SOURCE=BUILD/'cp32-ground-v1/e5.pt'

def start_net():
    ck=torch.load(SOURCE,map_location='cpu',weights_only=True);cc=ck['config']
    assert cc['model']==SHA and cc['split']==sha(SPLIT) and not cc['smoke'] and ck['epoch']==5
    net=Native(processor());got=net.load_state_dict(ck['adapters'],strict=False)
    assert not got.unexpected_keys and not any(k in got.missing_keys for k,p in net.named_parameters() if p.requires_grad and not k.startswith('bridge.'))
    return net


def sample(spec):
    n,flip,reverse=spec;order=list(range(12))[::-1 if reverse else 1]
    boxes=np.unique(labels(n),axis=0)
    if flip:boxes[:,1]=1.-boxes[:,1]
    return n,fetch(n,flip),boxes,target(n,flip,order),order


def stream(items):
    with ThreadPoolExecutor(2) as pool:
        jobs={i:pool.submit(sample,spec) for i,spec in enumerate(items[:4])}
        for i in range(len(items)):
            row=jobs.pop(i).result()
            if i+4<len(items):jobs[i+4]=pool.submit(sample,items[i+4])
            yield row


def smokelist(tr,num):
    hd=[];sd=[]
    for n in sorted(tr):
        path=where(n)
        if path.exists():(hd if path.stat().st_size>15e6 else sd).append(n)
    assert hd and sd
    return [max(hd,key=lambda n:len(labels(n))),sd[0],*hd[:num-2]]


def health_check(a):
    # This is a local finite training job. A partially written feature or a
    # failed extractor must not lead to fitting a subset without notice.
    if not a.await_cache:return
    _,tr,va=split();names=tr+va;deadline=time.monotonic()+5400
    while True:
        missing=sum(not where(n,f).is_file() for f in [False,True] for n in names)
        if missing==0:return
        state=ROOT52/'cache_state.json'
        if time.monotonic()>deadline or time.time()-state.stat().st_mtime>400:
            raise RuntimeError(f'Cache incomplete: {missing} views missing, check extraction')
        print('pending images',missing,flush=True);time.sleep(30)


def train(a):
    health_check(a)
    torch.set_num_threads(3);torch.manual_seed(a.seed);torch.cuda.set_per_process_memory_fraction(a.memory)
    assert json.loads((ROOT52/'config.json').read_text())==CONF and sha(BASE/'model.safetensors')==SHA
    meta,tr,va=split();tr=sorted(meta if a.full else tr)
    if a.smoke:tr=smokelist(tr,a.smoke)
    else:
        assert all(where(n,f).is_file() for n in tr for f in (0,1))
        if not a.full:assert not set(tr)&set(va)
    n=len(tr);assert n%a.accum==0;nb=n//a.accum;out=BUILD/a.name
    args={k:v for k,v in vars(a).items() if k not in ('resume','memory','await_cache')}
    cfg=dict(**args,split=sha(SPLIT),base=SHA,source=sha(SOURCE),cache=CONF,model=sha(Path(__file__).with_name('cp52_model.py')),size=n)
    net=start_net();joint=list(net.bridge.parameters());adapters=net.base_trainables;params=adapters+joint
    opt=torch.optim.AdamW([dict(params=adapters,base=a.lr),dict(params=joint,base=a.visual_lr)],weight_decay=.01,fused=True)
    steps=0
    if a.resume:
        s=torch.load(out/'last.pt',map_location='cpu',weights_only=True);assert s['config']==cfg
        net.restore(s['adapters']);opt.load_state_dict(s['optimizer']);steps=s['step'];del s
    else:out.mkdir(exist_ok=False);dump(out/'config.json',cfg)
    print('start',os.getpid(),n,'trainable',sum(x.numel() for x in params),'bridge',sum(x.numel() for x in joint),flush=True)
    net.train();opt.zero_grad(set_to_none=True);start=time.time()
    for e in range(steps//nb+1,a.epochs+1):
        tm=time.time();rng=random.Random(a.seed+e);names=tr.copy();rng.shuffle(names);torch.manual_seed(a.seed+e)
        plan=[(k,False if a.smoke else rng.random()<.5,rng.random()<.5) for k in names]
        offset=(steps%nb)*a.accum;recent=[]
        for j,(key,features,gt,ans,order) in enumerate(stream(plan[offset:]),offset+1):
            loss,values=net.objective(features,gt,ans,order,a.heat)
            (loss/a.accum).backward();recent.append(values)
            if a.smoke:print('smoke',j,features['visual'].shape,len(gt),values.tolist(),round(torch.cuda.max_memory_allocated()/2**20),flush=True)
            if j%a.accum:continue
            steps+=1;warm=max(1,round(a.epochs*nb*.055));frac=max(0.,(steps-warm)/max(a.epochs*nb-warm,1))
            mult=min(1.,steps/warm)*(.12+.88*.5*(1+math.cos(math.pi*frac)))
            for z in opt.param_groups:z['lr']=mult*z['base']
            if steps==1:
                for weights in (adapters,[module[-1].weight for module in net.bridge.mix],[net.bridge.heat.weight]):
                    assert all(q.grad is not None for q in weights) and float(sum(q.grad.abs().sum() for q in weights))>0
            norm=nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);opt.step();opt.zero_grad(set_to_none=True)
            if steps%10==0 or j==n or j-offset==a.accum:
                lm,hm,c=torch.stack(recent).mean(0).tolist();recent=[];dt=time.time()-tm
                rec=dict(epoch=e,epochs=a.epochs,step=steps,example=j,total=n,language=lm,heat=hm,coord=c,grad=float(norm),sec=round(dt,1),ips=round((j-offset)/dt,3),peak=round(torch.cuda.max_memory_allocated()/2**20))
                dump(out/'state.json',rec);print('TRAIN',rec,flush=True)
            if steps%50==0 or j==n:
                st=dict(epoch=e,step=steps,adapters=net.adapters(),config=cfg)
                if j==n:save(out/f'e{e}.pt',st)
                save(out/'last.pt',dict(**st,optimizer=opt.state_dict()))
    print('DONE',steps,round(time.time()-start,2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',default='cp52-native-f0-v1')
    for k,v in [('epochs',3),('accum',4),('smoke',0),('seed',5217)]:p.add_argument('--'+k,type=int,default=v)
    for k,v in [('lr',.000036),('visual_lr',.00032),('heat',.04),('memory',.9)]:p.add_argument('--'+k,type=float,default=v)
    for k in ['resume','full']:p.add_argument('--'+k,action='store_true')
    p.add_argument('--await-cache',action='store_true');train(p.parse_args())
