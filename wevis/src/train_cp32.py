"""Scene-held-out supervised WeVisOne training from frozen visual features."""
from __future__ import annotations
import argparse,json,random,time,math
from concurrent.futures import ThreadPoolExecutor
from cp32_lora import Grounder,processor,fetch,torch,cachepath,cfg,target,sha,BASE,SHA,BUILD
from cp32_inputs import split,SPLIT,dump,labels


def save(path,state):
    tmp=path.with_suffix('.tmp');torch.save(state,tmp);tmp.replace(path)


def stream(folder,ids,seed,flip,smoke):
    names=sorted(ids);rng=random.Random(seed);rng.shuffle(names)
    if smoke:names=[max(names,key=lambda n:len(labels(n))),*names[:smoke-1]]
    recipes=[]
    for n in names:
        f=rng.randrange(2) if flip else 0
        order=list(range(12))
        if rng.random()<.5:order.reverse()
        recipes.append((n,f,order))
    def load(rec):
        n,f,order=rec
        return n,fetch(folder,n,f),target(n,f,order),order
    with ThreadPoolExecutor(max_workers=2) as w:
        jobs={j:w.submit(load,r) for j,r in enumerate(recipes[:4])}
        for i in range(len(recipes)):
            batch=jobs.pop(i).result()
            if i+4<len(recipes):jobs[i+4]=w.submit(load,recipes[i+4])
            yield batch


@torch.no_grad()
def control(net,folder,ids):
    # Diagnostic only: teacher-forced loss is not a detection metric.
    net.eval();records=[]
    for n in sorted(ids):
        loss,terms=net.loss(fetch(folder,n),target(n),smooth=0.)
        records.append(torch.cat([loss[None],terms]))
    net.train()
    return torch.stack(records).mean(0).tolist()


def train(a):
    torch.set_num_threads(3);torch.manual_seed(a.seed)
    _,tr,va=split();folder=cachepath(cfg(a.edge,a.sensor,not a.gray));out=BUILD/a.name
    config={k:v for k,v in vars(a).items() if k!='resume'}
    config.update(split=sha(SPLIT),model=SHA)
    if not a.smoke:assert len(tr)%a.accumulate==0
    assert sha(BASE/'model.safetensors')==SHA
    n=(a.smoke or len(tr));nb=math.ceil(n/a.accumulate)
    net=Grounder(processor(),a.rank,checkpoint=not a.no_checkpoint,first=a.first)
    opt=torch.optim.AdamW(net.base_trainables,lr=a.lr,weight_decay=.005,fused=True)
    step=0;start_epoch=1;skip=0
    if a.resume:
        prev=torch.load(out/'last.pt',map_location='cpu',weights_only=True)
        assert prev['config']==config
        net.restore(prev['adapters']);opt.load_state_dict(prev['optimizer']);step=prev['step']
        start_epoch=step//nb+1;skip=step%nb;del prev
    else:
        out.mkdir(exist_ok=False);dump(out/'config.json',config)
    diag=random.Random(321).sample(sorted(va),a.diag)
    print('start',config,'examples',n,'parameters',sum(p.numel() for p in net.base_trainables),flush=True)
    net.train();opt.zero_grad(set_to_none=True);begin=time.time()
    for e in range(start_epoch,a.epochs+1):
        epoch=time.time();avg=[]
        for j,(name,features,ans,order) in enumerate(stream(folder,tr,a.seed+e,a.flip,a.smoke),1):
            if j<=skip*a.accumulate:continue
            size=min(a.accumulate,n-((j-1)//a.accumulate)*a.accumulate)
            loss,terms=net.loss(features,ans,order,a.smooth)
            (loss/size).backward();avg.append(torch.cat([loss.detach()[None],terms]))
            if j%a.accumulate and j!=n:continue
            step+=1
            progress=step/(nb*a.epochs);warm=max(1,round(nb*a.epochs*.05))
            lr=a.lr*min(1.,step/warm)*(.25+.75*.5*(1+math.cos(math.pi*progress)))
            if a.smoke:lr=a.lr
            for g in opt.param_groups:g['lr']=lr
            norm=torch.nn.utils.clip_grad_norm_(net.base_trainables,1.,error_if_nonfinite=True)
            if step==1 and not float(norm)>0:raise RuntimeError('Adapter gradients missing')
            opt.step();opt.zero_grad(set_to_none=True)
            if j<=a.accumulate or step%10==0 or j==n:
                summary=torch.stack(avg).mean(0).tolist();avg=[]
                rec=dict(epoch=e,step=step,example=j,total=n,lr=lr,loss=summary[0],coord=summary[1],
                         syntax=summary[2],grad=float(norm),seconds=time.time()-epoch,peak=round(torch.cuda.max_memory_allocated()/2**20))
                print('TRAIN',json.dumps(rec),flush=True);dump(out/'state.json',rec)
            if step%a.snapshot==0 or j==n:
                st=dict(config=config,adapters=net.adapters(),epoch=e,step=step)
                if j==n:save(out/f'e{e}.pt',st)
                save(out/'last.pt',dict(**st,optimizer=opt.state_dict()))
        skip=0
        if not a.smoke and a.diag:
            metrics=control(net,folder,diag);dump(out/f'loss{e}.json',metrics)
            print('teacher_forced_validation',e,metrics,round(time.time()-begin,1),flush=True)
    print('DONE',step,round(time.time()-begin,2),flush=True)


def parser():
    p=argparse.ArgumentParser();p.add_argument('--name',required=True)
    for k,v in [('edge',1280),('sensor',512),('rank',16),('epochs',5),('first',0),('accumulate',4),('seed',3201),('snapshot',50),('diag',32),('smoke',0)]:
        p.add_argument('--'+k,type=int,default=v)
    for k in ['resume','no-checkpoint','gray','flip']:p.add_argument('--'+k,action='store_true')
    p.add_argument('--lr',type=float,default=1.e-4);p.add_argument('--smooth',type=float,default=.22)
    return p


if __name__=='__main__':train(parser().parse_args())
