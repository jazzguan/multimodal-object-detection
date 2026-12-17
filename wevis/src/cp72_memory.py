"""Independent patch retrieval detector. Learn a contrastive metric; vote from training exemplars."""
import time
from concurrent.futures import ThreadPoolExecutor
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.ops import batched_nms,box_convert
from cp22_data import BUILD,CACHE,split,dump
from cp45_panels import read,truth,DEST,arr,iou,np
from cp55_route import transfer
from cp63_supplement import matches
from pool_metrics import map_on

DST=BUILD/'cp72'
BANK=BUILD/'cp67-tokens-f0-v1'
CONV=BUILD/'cp63-pyramid-v1'
H,W=54,96


def conv(n):
    t=torch.load(CONV/(n+'.pt'),map_location='cpu',mmap=True,weights_only=True)
    return (t['p1'].float()*t['s1']).half()


def batches(val):
    first,last=(50,63) if val else (0,50)
    with ThreadPoolExecutor(3) as pool:
        for j in range(first,last):
            data=torch.load(BANK/f'part{j:03d}.pt',map_location='cpu',weights_only=True)
            assert not data['flip']
            names=data['names']
            convs=list(pool.map(conv,names))
            for i in range(0,len(names),8):
                rgb=torch.stack(convs[i:i+8]).cuda().float()
                xs=[F.normalize(rgb,dim=1)*1.6]
                for w,z in zip([1.2,.55,.45],data['tensors']):
                    up=F.interpolate(z[i:i+8].cuda().float(),(H,W),mode='bilinear',align_corners=False)
                    xs.append(F.normalize(up,dim=1)*w)
                x=torch.cat(xs,1).permute(0,2,3,1).reshape(len(rgb),H*W,-1)
                yield names[i:i+8],x


def examples(train):
    meta=read(CACHE/'fit.json')['images']
    all_x=[]
    all_y=[]
    all_box=[]
    seen=[]
    rng=np.random.default_rng(72)
    for names,x in batches(False):
        seen.extend(names)
        xx=[];yy=[];bb=[]
        for i,n in enumerate(names):
            gt=np.unique(np.array(meta[n]['labels']).reshape(-1,5),axis=0)
            cells=np.zeros((H,W),bool)
            pos={}
            for c,cx,cy,w,h in sorted(gt,key=lambda a:-a[3]*a[4]):
                u,v,w,h=np.array([cx,cy,w,h])*[W,H,W,H]
                cells[max(0,int(v-.55*h-1)):int(v+.55*h+2),max(0,int(u-.55*w-1)):int(u+.55*w+2)]=True
                a,b=int(u),int(v)
                if 0<=a<W and 0<=b<H:
                    pos[b*W+a]=(int(c),[u-a-.5,v-b-.5,w,h])
            neg=np.flatnonzero(~cells.ravel())
            for k in rng.choice(neg,min(80,len(neg)),replace=False):
                pos[k]=(12,[0,0,0,0])
            xx.extend([k+i*H*W for k in pos])
            yy.extend(t[0] for t in pos.values())
            bb.extend(t[1] for t in pos.values())
        all_x.append(x.flatten(0,1)[xx].half())
        all_y+=yy
        all_box+=bb
        if len(seen)%320==0:
            print('dictionary images',len(seen))
    assert sorted(seen)==sorted(train)
    return torch.cat(all_x).float(),torch.tensor(all_y,device='cuda'),torch.tensor(all_box,dtype=torch.float32,device='cuda')


class Metric(nn.Module):
    def __init__(self):
        super().__init__()
        self.key=nn.Sequential(nn.Linear(1024,384),nn.LayerNorm(384),nn.GELU(),nn.Dropout(.15),nn.Linear(384,128))
        self.classify=nn.Linear(128,13)
        self.shape=nn.Linear(128,4)

    def forward(self,x):
        z=self.key(x)
        return F.normalize(z,dim=-1),self.classify(z),self.shape(z)


def train_metric(x,y,box):
    net=Metric().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.025)
    pos=torch.where(y<12)[0]
    neg=torch.where(y==12)[0]
    inv=y[pos].bincount().float().rsqrt()[y[pos]]
    for ep in range(20):
        ids=pos[torch.multinomial(inv,256*48,replacement=True)].view(-1,256)
        bg=neg[torch.randint(len(neg),(48,512),device='cuda')]
        stat=torch.zeros((),device='cuda')
        for i,b in zip(ids,bg):
            rows=torch.cat([i,b])
            z,score,shape=net(x[rows])
            cls=F.cross_entropy(score,y[rows])
            # Nearby aspect and size define positives within each category.
            geometry=torch.cat([box[i,:2],box[i,2:].log()],1)
            d=torch.cdist(geometry[:,2:],geometry[:,2:])
            pair=(y[i,None]==y[i][None,:])&(d<.6)&(i[:,None]!=i)
            sim=(z[:256]@z.T)/.11
            selfmask=i[:,None]==rows[None,:]
            logp=F.log_softmax(sim.masked_fill(selfmask,-1e4),-1)[:,:256]
            metric=-((logp*pair).sum(1)/pair.sum(1).clamp(min=1)).mean()
            loss=cls+.15*metric+F.smooth_l1_loss(shape[:256],geometry,beta=.2)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            stat+=loss.detach()
        if ep%5==4:
            print('metric epoch',ep+1,'loss',round(stat.item()/48,4))
    net.eval()
    with torch.no_grad():
        keys=net(x[pos])[0]
        per_class=[(keys[y[pos]==k],box[pos[y[pos]==k]]) for k in range(12)]
    torch.save(dict(net=net.state_dict(),memory=per_class),DST/'metric.pt')
    return net,per_class


@torch.no_grad()
def detect(x,net,bank):
    z,cls,shape=net(x)
    prob=cls.softmax(-1)[:,:,:12].transpose(1,2)
    peak=F.max_pool2d(prob.reshape(-1,12,H,W),3,1,1).flatten(2)
    val,ids=(prob*(prob==peak)).topk(32,dim=2)
    n=len(x)
    pred=[]
    for c,(keys,labels) in enumerate(bank):
        u=ids[:,c]
        scores=val[:,c]
        bi=torch.arange(n,device=x.device)[:,None]
        sim=z[bi,u]@keys.T
        weights,k=sim.topk(min(8,len(keys)))
        conf=scores*weights[:,:,0].clamp(0,1)**2
        d=labels[k]
        geo=torch.cat([d[:,:,:,:2],d[:,:,:,2:].log()],3)
        shift=(geo*(weights*25).softmax(2)[:,:,:,None]).sum(2)
        shift=.7*shift+.3*shape[bi,u]
        center=torch.stack([u%W,u//W],2).float()+.5+shift[:,:,:2]
        b=torch.cat([center,shift[:,:,2:].exp()],2)/x.new_tensor([W,H,W,H])
        b=box_convert(box_convert(b,'cxcywh','xyxy').clamp(0,1),'xyxy','cxcywh')
        pred.append(torch.cat([torch.full_like(conf[:,:,None],c),b,conf[:,:,None]],2))
    out=[]
    for a in torch.cat(pred,1):
        keep=batched_nms(box_convert(a[:,1:5],'cxcywh','xyxy'),a[:,5],a[:,0],.38)
        out.append(a[keep[:100]].tolist())
    return out


def audit(p):
    g=truth()
    r=map_on(p,g,sorted(g))
    print('detector',r['map50_95'],r['map50'])
    rep={'map':float(r['map50_95']),'ap50':float(r['map50'])}
    for tag in ['two400','three53']:
        base=transfer(read(BUILD/'fold0'/f'{tag}.json'),read(DEST/f'cp37-{tag}.json'))
        q={}
        added=0
        for n,old in base.items():
            q[n]=list(old)
            for v in p[n][:10]:
                if len(q[n])>=100 or v[-1]<.35:
                    break
                a=arr(q[n])
                ov=iou(arr([v]),a)[0]
                if ((ov>.35)&(v[0]==a[:,0])).any() or (ov>.65).any():
                    continue
                q[n].append(v[:5]+[.035*v[5]])
                added+=1
            q[n].sort(key=lambda b:-b[-1])
        ids=sorted(base)
        delta=map_on(q,g,ids)['map50_95']-map_on(base,g,ids)['map50_95']
        net=(matches(q,g)-matches(base,g)).tolist()
        rep[tag]=dict(delta=float(delta),net=net,added=added)
        print(tag,rep[tag])
    dump(DST/'audit.json',rep)


def main():
    torch.set_num_threads(2)
    torch.manual_seed(7201)
    torch.set_float32_matmul_precision('high')
    DST.mkdir(exist_ok=True)
    start=time.time()
    _,tr,va=split()
    if (DST/'metric.pt').exists():
        d=torch.load(DST/'metric.pt',weights_only=True)
        net=Metric().cuda().eval()
        net.load_state_dict(d['net'])
        bank=d['memory']
    else:
        net,bank=train_metric(*examples(tr))
    p={}
    for names,x in batches(True):
        p.update(zip(names,detect(x,net,bank)))
    assert sorted(p)==sorted(va)
    dump(DST/'pred.json',p)
    print('elapsed',time.time()-start)
    audit(p)


if __name__=='__main__':
    main()
