"""CP29: a small, independent multimodal point detector for low-res class 10.
The detector learns from the prescribed training folds; no base predictions or
other split data enter the detector. No use of file names as model inputs.
"""
import argparse,copy,time,json,math
import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F
from torchvision.models import resnet18,ResNet18_Weights
from torchvision.ops import nms
from cp22_data import CACHE,BUILD,SPLIT,ROOT,sha,dump,split,read_image,labels
from cp22_refiner import corners,center
from metrics import evaluate_map


def conv(i,o,k=3,stride=1):
    return nn.Sequential(nn.Conv2d(i,o,k,stride,k//2,bias=False),nn.BatchNorm2d(o),nn.SiLU())


class PointDetector(nn.Module):
    def __init__(self,pretrain=True,rgb=False):
        super().__init__()
        rn=resnet18(weights=ResNet18_Weights.DEFAULT if pretrain else None)
        self.rgb=rgb
        self.body=nn.ModuleList([nn.Sequential(rn.conv1,rn.bn1,rn.relu,rn.maxpool,rn.layer1),rn.layer2,rn.layer3])
        self.lateral=nn.ModuleList([conv(k,64,1) for k in [64,128,256]])
        self.sense=nn.Sequential(conv(5,32,5,2),conv(32,48,3,2),conv(48,48))
        self.merge=nn.Sequential(conv(64*3+48,96,1),conv(96,96),conv(96,64))
        self.score=nn.Sequential(conv(64,48),nn.Conv2d(48,1,1))
        self.reg=nn.Sequential(conv(64,64),conv(64,48),nn.Conv2d(48,4,1))
        nn.init.constant_(self.score[-1].bias,-4.4)
        nn.init.zeros_(self.reg[-1].bias)
        self.register_buffer('m',torch.tensor([.485,.456,.406,.44,.35])[None,:,None,None])
        self.register_buffer('s',torch.tensor([.23,.225,.225,.26,.32])[None,:,None,None])

    def forward(self,image):
        x=(image.permute(0,3,1,2).float()/255.-self.m)/self.s
        if self.training:
            rnd=lambda k:torch.rand(len(x),k,1,1,device=x.device)
            x=x*(.75+.50*rnd(5))+.58*(rnd(5)-.5)
            x[:,3:]*=rnd(2)>.20
            if not self.rgb:x[:,:3]*=(rnd(1)>.03)
        if self.rgb:x[:,3:]=0
        a=self.body[0](x[:,:3]);b=self.body[1](a);c=self.body[2](b)
        layers=[F.interpolate(layer(t),a.shape[-2:],mode='bilinear',align_corners=False) for layer,t in zip(self.lateral,(a,b,c))]
        z=self.merge(torch.cat([*layers,self.sense(x)],dim=1))
        return self.score(z).float(),self.reg(z).float()


def collection(fold,mode):
    metadata,tr,va=split(fold)
    names=sorted(va if mode=='val' else tr)
    out={}
    for n in names:
        arr=np.load(CACHE/(n+'.npy'),mmap_mode='r',allow_pickle=False)
        if arr.shape[:2]!=(360,640):continue
        g=labels(n);g=np.unique(g[g[:,0]==10],axis=0)
        out[n]=(np.array(arr),g)
    return out


class Crops:
    def __init__(self,ds,side,seed):
        self.ds=list(ds.values());self.side=side;self.rng=np.random.default_rng(seed)
        self.pos=[(i,j) for i,(_,g) in enumerate(self.ds) for j in range(len(g))]
        self.neg=[i for i,(_,g) in enumerate(self.ds) if not len(g)]

    def sample(self):
        r=self.rng;s=self.side;u=r.random();z=np.exp(r.uniform(np.log(1.0),np.log(3.4)))
        if u<.65:
            i,j=self.pos[r.integers(len(self.pos))];cx,cy=self.ds[i][1][j,1:3]*[640,360]
            x0,y0=np.array([cx,cy])-s/z*r.uniform(.14,.86,2)
        else:
            i=r.choice(self.neg) if self.neg and u>.91 else r.integers(len(self.ds))
            x0,y0=r.random(2)*(np.array([640,360])-s/z)
        im,g=self.ds[i];mat=np.array([[z,0,-x0*z],[0,z,-y0*z]])
        patch=cv2.warpAffine(im,mat,(s,s),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        boxes=corners(g[:,1:5])*[640,360,640,360]
        boxes=(boxes-np.tile([x0,y0],2))*z
        flip=r.random()<.5
        if flip:
            patch=patch[:,::-1].copy();boxes[:,[0,2]]=s-boxes[:,[2,0]]
        boxes=center(boxes.clip(0,s))
        boxes=boxes[(boxes[:,2:]>5.).all(1)]
        if r.random()<.18:patch=cv2.GaussianBlur(patch,(3,3),float(r.uniform(.4,1.1)))
        return patch,boxes

    def batch(self,n):
        h=self.side//4
        imgs=[];target=np.zeros((n,6,h,h),np.float32)
        for i in range(n):
            patch,boxes=self.sample();imgs.append(patch)
            for x,y,w,t in boxes/4.:
                cx,cy=int(x),int(y);sigma=max(.83,min(3.6,(w*t)**.5*.11))
                radius=math.ceil(sigma*3.)
                xa,xb=max(cx-radius,0),min(h,cx+radius+1);ya,yb=max(cy-radius,0),min(h,cy+radius+1)
                px,py=np.meshgrid(np.arange(xa,xb),np.arange(ya,yb));d2=(px-cx)**2+(py-cy)**2
                slot=target[i,:,ya:yb,xa:xb]
                slot[0]=np.maximum(slot[0],np.exp(-.5*d2/(sigma**2)))
                weight=np.maximum(0.,1-d2*.35);mask=weight>slot[1]
                v=np.stack([weight,x-px-.5,y-py-.5,np.full_like(weight,np.log(w/12)),np.full_like(weight,np.log(t/6))])
                slot[1:,mask]=v[:,mask]
        return np.stack(imgs),target


def cost(values,t):
    heat,raw=values;y=t[:,0:1];m=t[:,1:2];p=heat.sigmoid()
    den=(y==1).sum().clamp_min(1)
    pos=-((y==1)*F.logsigmoid(heat)*(1-p)**2).sum()/den
    neg=-((1-y)**4*F.logsigmoid(-heat)*p**2).sum()/den
    delta=F.smooth_l1_loss(raw,t[:,2:],reduction='none',beta=.16)
    reg=((delta[:,:2].sum(1,True)*.48+delta[:,2:].sum(1,True)*1.9)*m).sum()/m.sum().clamp_min(1)
    return pos+neg+reg


@torch.inference_mode()
def detect(net,images,scale=2.,flip=False,minimum=.025):
    # Pad only the bottom/right, preserving the original sampling phase.
    net.eval();w,h=round(640*scale),round(360*scale)
    def resize(im):
        im=cv2.resize(im,(w,h),interpolation=cv2.INTER_LINEAR)
        return cv2.copyMakeBorder(im,0,-h%16,0,-w%16,cv2.BORDER_REPLICATE)
    img=torch.as_tensor(np.stack([resize(im[:,::-1] if flip else im) for im in images]),device='cuda')
    with torch.autocast('cuda',dtype=torch.bfloat16):z,r=net(img)
    p=z.sigmoid();keep=(p==F.max_pool2d(p,3,1,1))&(p>=minimum)
    results=[]
    for i in range(len(images)):
        y,x=torch.nonzero(keep[i,0],as_tuple=True);score=p[i,0,y,x]
        a=r[i,:,y,x].T
        xy=(torch.stack([x,y],1)+.5+a[:,:2].clamp(-1,1))*4
        wh=a[:,2:].clamp(-2.5,2.25).exp()*a.new_tensor([48.,24.])
        if flip:xy[:,0]=w-xy[:,0]
        q=torch.cat([xy-wh*.5,xy+wh*.5],1)/a.new_tensor([w,h,w,h]);q=q.clamp(0,1)
        valid=((q[:,2:]-q[:,:2])>1e-5).all(1);q=q[valid];score=score[valid]
        ind=nms(q,score,.45)[:32]
        box=center(q[ind].cpu().numpy());sc=score[ind].cpu().numpy()
        results.append([[10,*map(float,b),float(f)] for b,f in zip(box,sc)])
    return results


def val(net,samples,scale=2.,flip=False,batch=4):
    names=sorted(samples);out={}
    for i in range(0,len(names),batch):
        part=names[i:i+batch]
        out.update(zip(part,detect(net,[samples[n][0] for n in part],scale=scale,flip=flip)))
    return out


def metrics(p,ds):
    names=sorted(ds)
    m=evaluate_map([p[n] for n in names],[ds[n][1] for n in names])
    return m['per_class'][10]


def train(a):
    from concurrent.futures import ThreadPoolExecutor
    from train_cp22 import atomic_save
    start=time.time();torch.manual_seed(a.seed);torch.set_num_threads(3)
    torch.set_float32_matmul_precision('high')
    folder=BUILD/a.name;folder.mkdir(exist_ok=False)
    trainset=collection(a.fold,'train');valset=collection(a.fold,'val')
    ds=Crops(trainset,a.side,a.seed)
    print('fit, val, objects, negatives',len(trainset),len(valset),len(ds.pos),len(ds.neg),flush=True)
    net=PointDetector(rgb=a.rgb).to(device='cuda',memory_format=torch.channels_last)
    ema=copy.deepcopy(net).eval().requires_grad_(False)
    opt=torch.optim.AdamW([dict(params=net.body.parameters(),base=a.lr*.17),dict(params=[v for k,v in net.named_parameters() if not k.startswith('body.')],base=a.lr)],lr=a.lr,weight_decay=.01,fused=True)
    args=dict(**vars(a),split_sha=sha(SPLIT));dump(folder/'config.json',args);best=-1
    with ThreadPoolExecutor(max_workers=1) as pool:
        prev=pool.submit(ds.batch,a.batch)
        for k in range(1,a.steps+1):
            xx,yy=prev.result();prev=pool.submit(ds.batch,a.batch)
            x=torch.as_tensor(xx,device='cuda');y=torch.as_tensor(yy,device='cuda')
            rate=min(.1+.9*k/125,1.)*(.1+.9*.5*(1+math.cos(math.pi*k/a.steps)))
            for g in opt.param_groups:g['lr']=g['base']*rate
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):r=net(x)
            loss=cost(r,y);loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),4.,error_if_nonfinite=True);opt.step()
            with torch.no_grad():
                alpha=max(.026,2./(k+1));torch._foreach_lerp_(list(ema.parameters()),[v.detach() for v in net.parameters()],alpha)
                for ev,nv in zip(ema.buffers(),net.buffers()):
                    if ev.is_floating_point():ev.lerp_(nv,alpha)
                    else:ev.copy_(nv)
            if k==1 or not k%100:print('step',k,'loss',round(loss.item(),4),'grad',round(norm.item(),3),'time',round(time.time()-start,1),flush=True)
            if k%a.eval_every==0 or k==a.steps:
                pred=val(ema,valset);m=metrics(pred,valset)
                m.update(step=k,elapsed=time.time()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20)
                state=dict(config=args,net=ema.state_dict(),step=k)
                if m['ap']>best:
                    atomic_save(folder/'best.pt',state);best=m['ap']
                if k in (400,800,1200,1600,2400,a.steps):atomic_save(folder/f'step{k}.pt',state)
                dump(folder/f'val{k}.json',pred);dump(folder/'state.json',m)
                print('VAL',json.dumps(m),flush=True)
                with (folder/'metrics.jsonl').open('a') as file:file.write(json.dumps(m)+chr(10))
    print('DONE',flush=True)

if __name__=='__main__':
    d=argparse.ArgumentParser();d.add_argument('--fold',type=int,default=0);d.add_argument('--seed',type=int,default=2901)
    d.add_argument('--side',type=int,default=288);d.add_argument('--batch',type=int,default=16);d.add_argument('--steps',type=int,default=2400)
    d.add_argument('--lr',type=float,default=.0013);d.add_argument('--eval-every',type=int,default=200)
    d.add_argument('--name',default='cp29-tri-f0');d.add_argument('--rgb',action='store_true');train(d.parse_args())
