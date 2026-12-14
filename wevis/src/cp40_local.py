"""Small per-object boundary predictor on signed, multimodal background residuals."""
import numpy as np,cv2,json,time,math,argparse
from pathlib import Path
from cp40_features import channels,D,images,split,SPLIT,sha,dump
from cp22_data import BUILD,labels
from cp29_compare import load,stats
import torch
from torch import nn
from torch.nn import functional as F

SZ=np.array([48,32]);RES=np.array([640,360]);REG=np.tile(RES,2)


def conv(a,b,s=1):
    return nn.Sequential(nn.Conv2d(a,b,3,stride=s,padding=1,bias=False),nn.BatchNorm2d(b),nn.SiLU())


class Local(nn.Module):
    def __init__(self,inch=12):
        super().__init__()
        self.body=nn.Sequential(conv(inch,20),conv(20,24,2),conv(24,32),conv(32,48,2),conv(48,48),conv(48,48))
        self.head=nn.Sequential(nn.Flatten(),nn.Linear(48*20+2,96),nn.SiLU(),nn.Dropout(.15),nn.Linear(96,4))
        self.heat=nn.Conv2d(48,1,1)

    def forward(self,x,wh):
        b=self.body(x);v=F.avg_pool2d(b,(2,4)).flatten(1)
        h=F.adaptive_avg_pool2d(b,(1,8)).flatten(1)
        return self.head(torch.cat([v,h,wh],dim=1)),self.heat(b)


def crop(im,p):
    x,y,w,h=p;dx,dy=2.1*p[2:]/SZ
    m=np.array([[dx,0,x-.5-dx*(SZ[0]-1)/2],[0,dy,y-.5-dy*(SZ[1]-1)/2]],np.float32)
    return cv2.warpAffine(im,m,tuple(SZ),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)


def dataset(a,tr,out):
    samples=[]
    for n in tr:
        g=labels(n);g=np.unique(g[g[:,0]==10],axis=0)
        if not len(g):continue
        bg=np.load(out/(n+'.npy'));x=channels(a[n],bg[:,:,:3],bg[:,:,3:])
        for b in g:
            box=b[1:5]*REG;lo=np.maximum(np.floor(box[:2]-box[2:]*2.5).astype(int),0);hi=np.minimum(np.ceil(box[:2]+box[2:]*2.5).astype(int),RES)
            box[:2]-=lo;samples.append((x[lo[1]:hi[1],lo[0]:hi[0]].copy(),box))
    return samples


def sample(ds,rng,batch):
    z=[];ys=[];ws=[];r=rng.normal(size=(batch,4)).clip(-2.,2.)
    flip=rng.random(batch)<.5
    for j,i in enumerate(rng.integers(len(ds),size=batch)):
        im,g=ds[i];p=g.copy();wh=g[2:];p[:2]+=r[j,:2]*(wh*.05+.65);p[2:]*=np.exp(r[j,2:]*(.09+1.2/wh))
        target=np.r_[(g[:2]-p[:2])/p[2:],np.log(wh/p[2:])]
        a=crop(im,p)
        if flip[j]:a=a[:,::-1];target[0]*=-1
        z.append(a);ys.append(target);ws.append(p[2:])
    return np.stack(z),np.stack(ws),np.stack(ys)


def inputs(a,w,device):
    x=torch.as_tensor(a,device=device,dtype=torch.float32).permute(0,3,1,2)
    t=torch.as_tensor(w,device=device,dtype=torch.float32)
    return x,torch.log(t/t.new_tensor([30.,18.]))


def fit(ds,steps,batch,seed,device):
    rng=np.random.default_rng(seed);torch.manual_seed(seed)
    net=Local().to(device,memory_format=torch.channels_last);opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.03)
    gx=(torch.arange(12,device=device)+.5)/12-.5;gy=(torch.arange(8,device=device)+.5)/8-.5
    coef=torch.tensor([14.,12.,7.,6.],device=device);avg=[]
    for i in range(steps):
        a,w,y=sample(ds,rng,batch);x,t=inputs(a,w,device);g=torch.as_tensor(y,device=device,dtype=torch.float32)
        jitter=torch.rand(batch,1,3,1,1,device=device)*.4+.8
        x=(x.view(batch,4,3,32,48)*jitter).view(batch,12,32,48).contiguous(memory_format=torch.channels_last)
        x[:,6:]*=(torch.rand(batch,1,1,1,device=device)>.10)
        pred,mask=net(x,t)
        u=(gx[None,:]*2.1-g[:,0:1]).abs();v=(gy[None,:]*2.1-g[:,1:2]).abs()
        target=((g[:,2:3].exp()*.5-u)*14).sigmoid()[:,None,:]*((g[:,3:4].exp()*.5-v)*10).sigmoid()[:,:,None]
        loss=F.smooth_l1_loss(pred,g*coef,beta=.4)+.3*F.binary_cross_entropy_with_logits(mask[:,0],target)
        for group in opt.param_groups:group['lr']=.0025*(.07+.93*math.cos(i*math.pi/(2*steps))**2)*min((i+1)/25.,1.)
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
        avg.append(loss.detach())
        if i+1 in (1,100,steps):
            print('step',i+1,round(float(torch.stack(avg).mean()),5),flush=True);avg=[]
    return net.eval()


@torch.inference_mode()
def refine(net,im,rows,device):
    if not rows:return []
    boxes=np.asarray(rows)[:,1:5]*REG
    scale=[1.,.90,1.1];zz=[];props=[]
    for p in boxes:
        for z in scale:
            q=p.copy();q[2:]*=z;zz.append(crop(im,q));props.append(q)
    props=np.array(props);x,t=inputs(np.stack(zz),props[:,2:],device)
    raw=net(torch.cat([x,x.flip(-1)]),torch.cat([t,t]))[0].cpu().numpy()
    a,b=np.split(raw,2);b[:,0]*=-1;delta=(a+b)*.5/[14,12,7,6]
    new=props.copy();new[:,:2]+=props[:,2:]*delta[:,:2];new[:,2:]*=np.exp(delta[:,2:].clip(-.4,.4))
    p=new.reshape(len(rows),len(scale),4).mean(1)/REG
    lo=(p[:,:2]-p[:,2:]*.5).clip(0,1);hi=(p[:,:2]+p[:,2:]*.5).clip(0,1)
    return [[int(row[0]),*q.tolist(),float(row[5])] for row,q in zip(rows,np.c_[(lo+hi)*.5,hi-lo],strict=True)]


def train(a):
    torch.set_num_threads(a.threads);start=time.time();raw=images();prior=load(BUILD/'cp29-compare-tri-800-1600-2400/oof.json')
    old=load(BUILD/'fold0/two400.json');leg=load(BUILD/'cp24-rank/all-65-two400.json')
    assert sorted(prior)==sorted(raw);truth={n:labels(n) for n in prior};dest=D/a.name;dest.mkdir(exist_ok=True,parents=True)
    scores={};oof={};mix={};rank={}
    for f in a.folds:
        out=D/f'fit{f}';meta=load(out/'meta.json');tr,va=meta['train'],meta['val']
        assert meta['split']==sha(SPLIT) and not set(tr)&set(va)
        ds=dataset(raw,tr,out);model=dest/f'f{f}.pt';cfg=dict(seed=a.seed+f,steps=a.steps,batch=a.batch,split=sha(SPLIT),fold=f)
        if model.exists():
            ck=torch.load(model,map_location='cpu',weights_only=True);assert ck['config']==cfg
            net=Local().to(a.device).eval();net.load_state_dict(ck['net'])
        else:
            net=fit(ds,a.steps,a.batch,a.seed+f,a.device);torch.save(dict(net=net.state_dict(),config=cfg),model)
        for n in va:
            bg=np.load(D/(n+'.npy'));x=channels(raw[n],bg[:,:,:3],bg[:,:,3:]);oof[n]=refine(net,x,prior[n],a.device)
            for source,store in [(old,mix),(leg,rank)]:
                if n in source:store[n]=refine(net,x,[r for r in source[n] if r[0]==10],a.device)
        def report(p,q,names):
            return [stats({n:case[n] for n in names},truth)['per_class'][10] for case in (p,q)]
        scores[f]=report(prior,oof,va);print('fold',f,*[(round(m['ap'],4),round(m['ap75'],4)) for m in scores[f]],'time',round(time.time()-start,2),flush=True)
        dump(dest/'pred.json',dict(oof=oof,mix=mix,rank=rank));dump(dest/'report.json',scores)
    for title,p,q in [('CP29',prior,oof),('47',old,mix),('24',leg,rank)]:
        if not q:continue
        scores[title]=report(p,q,sorted(q));print(title,scores[title],flush=True)
    dump(dest/'report.json',scores)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',default='local-v1');p.add_argument('--folds',type=int,nargs='+',default=range(5))
    p.add_argument('--steps',type=int,default=700);p.add_argument('--batch',type=int,default=40);p.add_argument('--seed',type=int,default=4024)
    p.add_argument('--threads',type=int,default=3);p.add_argument('--device',default='cpu');train(p.parse_args())
