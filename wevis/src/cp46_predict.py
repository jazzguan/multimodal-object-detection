"""Generate high resolution edge distributions and audit them across proposal strengths."""
from __future__ import annotations
import argparse,time
from cp46_detail import *
from cp45_panels import arr, truth, evaluate, DEST, WV
from cp30_fusion import iou
from pool_metrics import map_on


def restore(folder,epoch):
    ck=torch.load(folder/f'e{epoch}.pt',map_location='cpu',weights_only=True);cfg=ck['config']
    assert cfg['split']==sha(SPLIT) and ck['epoch']==epoch
    model=Detail(cfg['side'],False);model.load_state_dict(ck['ema']);return model.to(device='cuda',memory_format=torch.channels_last).eval()


@torch.inference_mode()
def infer(model,p,batch=48,z=1.65,flip=False,cut=.025,test=False):
    source=ROOT/'data/Test1000'
    if test:paths={v.stem:v.name for v in (source/'visible').glob('*') if v.is_file()};assert set(paths)==set(p) and len(p)==1000
    def materialize(n):
        x=read_image(source,paths[n]) if test else np.load(CACHE/(n+'.npy'),mmap_mode='r')
        dims=np.tile(x.shape[1::-1],2);records=[]
        for j,b in enumerate(p[n]):
            if b[5]<cut:continue
            base=np.asarray(b[1:5])*dims;window=context_box(base,z)
            records.append((n,j,int(b[0]),render(x,window,model.side),window,base))
        return records
    outputs={n:np.zeros((len(v),12),float) for n,v in p.items()}
    def step(rows):
        n,j,c,patch,window,box=zip(*rows,strict=True);window=np.asarray(window);box=np.asarray(box)
        x=torch.as_tensor(np.stack(patch),device='cuda');cls=torch.tensor(c,device='cuda');wh=torch.as_tensor(np.log(window[:,2:]/100.),dtype=torch.float32,device='cuda')
        if flip:x=torch.cat([x,x.flip(2)]);cls=cls.repeat(2);wh=wh.repeat(2,1)
        with torch.autocast('cuda',dtype=torch.bfloat16):logits,u=model(x,cls,wh)
        if flip:
            y,f=logits.chunk(2);f=f[:,[2,1,0,3]];f[:,[0,2]]=f[:,[0,2]].flip(-1);logits=(f+y)*.5
            a,b=u.chunk(2);u=(a+b[:,[2,1,0,3]])*.5
        mean,unc=model.distribution(logits);l=np.tile(window[:,2:],2);r=np.tile(box[:,2:],2)
        coord=(mean.cpu().numpy()-.5)*l+np.tile(window[:,:2],2)
        delta=(coord-corners(box))/r
        vals=np.c_[delta,unc.cpu().numpy()*l/r,torch.exp(u.clamp(-5,3)-3.5).cpu().numpy()*l/r]
        if not np.isfinite(vals).all():raise ValueError('non-finite boundary estimates')
        for name,k,value in zip(n,j,vals,strict=True):outputs[name][k]=value
    names=sorted(p);tasks=[]
    with ThreadPoolExecutor(4) as pool:
        for h in range(0,len(names),24):
            for chunk in pool.map(materialize,names[h:h+24]):
                tasks.extend(chunk)
                while len(tasks)>=batch:step(tasks[:batch]);del tasks[:batch]
        if tasks:step(tasks)
    return {n:t.tolist() for n,t in outputs.items()}


def move(prior,outputs,amount=.4,risk=True):
    pred={}
    for n,rows in prior.items():
        a=arr(rows);d=np.asarray(outputs[n],float).reshape(-1,12);assert len(a)==len(d)
        if len(a):
            rel=np.tile(a[:,3:5],2);shift=d[:,:4].clip(-.19,.19);unc=.55*d[:,4:8]+.45*d[:,8:12]
            scale=amount*np.clip(.042/(.01+unc),.10,1.) if risk else amount
            edges=corners(a[:,1:5]);t=(edges+rel*shift*scale).clip(0,1);active=(d[:,4]>0)&(t[:,2:]>t[:,:2]).all(1)
            a[active,1:5]=center(t[active]);assert (a[:,3:5]>0).all()
        pred[n]=a.tolist()
    return pred


def quick(model,folder,epoch,batch):
    g=truth();results={};start=time.time()
    for title,path in [('base',BUILD/'fold0/two400.json'),('tm',BUILD/'fold0/three53.json'),('strong',DEST/'strong-two400.json')]:
        p=read(path);src=infer(model,p,batch,cut=.06);q=move(p,src);names=sorted(p)
        before=map_on(p,g,names);after=map_on(q,g,names)
        delta=[after[k]-before[k] for k in ['map50_95','map75','map50']]
        results[title]=dict(before=before,after=after,delta=delta)
        print('VAL',epoch,title,round(after['map50_95'],6),np.round(delta,6),round(time.time()-start,1),flush=True)
        dump(folder/f'val-e{epoch}.json',results)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',default='cp46-detail-f0');p.add_argument('--epoch',type=int,required=True);p.add_argument('--batch',type=int,default=48);a=p.parse_args()
    torch.set_num_threads(3);folder=BUILD/a.name;quick(restore(folder,a.epoch),folder,a.epoch,a.batch)
