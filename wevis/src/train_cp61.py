"""CP61: shared shift-equivariant edge scorer constrained by class and visual context."""
from cp61_profiles import np,D,BUILD,CACHE,split,sha,dump,SPLIT,N,R,NORMAL,read,time,Path,argparse,axes
import torch
from torch import nn
from torch.nn import functional as F


def data(tag):
    a=np.load(D/(tag+'.npz'));assert str(a['code'])==sha(Path(__file__).with_name('cp61_profiles.py')) and str(a['split'])==sha(SPLIT)
    rows=a['rows'];sizes=a['size'];y=a['y'];x=a['scan'];feat=a['feat'];wh=np.tile(rows[:,3:5]*sizes,2);step=np.clip(wh/67,.8,4.5)
    raw=np.eye(12,dtype='f')[rows[:,0].astype(int)];boundary=np.tile(rows[:,1:3]*sizes,2)*NORMAL+wh/2-np.tile(sizes,2)*(NORMAL>0)
    c=np.broadcast_to(raw[:,None,:],(len(rows),4,12));direction=np.broadcast_to(np.eye(4),(len(rows),4,4))
    meta=np.concatenate([c,direction,np.stack([np.log(wh/70),np.log(wh/np.roll(wh,1,1)),(boundary/step/8).clip(-1,0),step*.4],-1)],-1).astype('f')
    mask=(abs(y)<15.5);active=rows[:,5]>.012 if tag!='fit' else np.ones(len(rows),bool)
    def t(a):return torch.as_tensor(np.ascontiguousarray(a[active]))
    return dict(x=t(x),feat=t(feat),y=t(y.astype('f')),cond=t(meta),mask=t(mask),real=t(rows[:,5].astype('f')),idx=np.flatnonzero(active),size=sizes,step=step,rows=rows,names=a['names'].tolist(),counts=a['counts'].tolist())

class Scorer(nn.Module):
    def __init__(self):
        super().__init__();self.encoder=nn.Sequential(nn.Dropout(.34),nn.Linear(1536,48),nn.LayerNorm(48),nn.SiLU(),nn.Dropout(.32))
        self.cond=nn.Sequential(nn.Linear(68,64),nn.SiLU(),nn.Linear(64,96))
        self.stem=nn.Sequential(nn.Conv1d(61,48,1,bias=False),nn.BatchNorm1d(48),nn.SiLU())
        def block(k):return nn.Sequential(nn.Conv1d(48,48,k,padding=k//2,bias=False),nn.BatchNorm1d(48),nn.SiLU(),nn.Conv1d(48,48,1,bias=False),nn.BatchNorm1d(48))
        self.scan=nn.ModuleList([block(5),block(5),block(3)])
        self.head=nn.Sequential(nn.SiLU(),nn.Conv1d(48,24,1),nn.SiLU(),nn.Conv1d(24,1,1))
        self.register_buffer('grid',torch.arange(-R,R+1).float())

    def forward(self,x,feat,cond):
        scene=self.encoder(feat.float())[:,None].expand(-1,4,-1)
        gate,shift=self.cond(torch.cat((scene,cond),-1)).flatten(0,1).chunk(2,1)
        z=x.flatten(0,1).transpose(1,2).float().contiguous()
        z=self.stem(z);z=z+self.scan[0](z);z=z*(1+.5*gate[:,:,None])+shift[:,:,None]
        z=z+self.scan[1](z);z=z+self.scan[2](z)
        return self.head(z).reshape(-1,4,N)

@torch.no_grad()
def infer(net,d):
    net.eval();v=[]
    for sl in torch.arange(len(d['x'])).split(160):
        v.append(net(d['x'][sl],d['feat'][sl],d['cond'][sl]))
    out=np.zeros((len(d['rows']),4,N),'f');out[d['idx']]=torch.cat(v).numpy()
    return out


def train(a):
    torch.set_num_threads(a.threads);torch.manual_seed(a.seed);t0=time.time();out=D/a.name;out.mkdir(exist_ok=False)
    tr=data('fit');train_ids=set(tr['names']);assert train_ids==set(split()[1]);va={tag:data(tag) for tag in ['two400','three53']}
    assert all(not train_ids.intersection(v['names']) for v in va.values())
    cfg=dict(**vars(a),split=sha(SPLIT),code=sha(__file__),profile=sha(Path(__file__).with_name('cp61_profiles.py')));dump(out/'run.json',cfg)
    net=Scorer();opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.018);bs=128;n=len(tr['x']);steps=n//bs
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=a.lr,total_steps=steps*a.epochs,pct_start=.14,div_factor=8,final_div_factor=9)
    print('train',len(tr['x']),sum(p.numel() for p in net.parameters()),flush=True)
    for ep in range(1,a.epochs+1):
        start=time.time();net.train();measure=[]
        for j,sl in enumerate(torch.randperm(n)[:bs*steps].split(bs),1):
            logits=net(tr['x'][sl],tr['feat'][sl],tr['cond'][sl]);gt=tr['y'][sl];mask=tr['mask'][sl]
            d=net.grid-gt.unsqueeze(-1);q=(-.5*(d/.77)**2).softmax(-1)
            spread=3.0+4.5*(1-tr['real'][sl,None,None]);prior=-(.5*(net.grid/spread)**2).clamp_max(11)
            # Partial pooling with a proposal prior, independent of the target location.
            pred=logits+prior;ce=-(pred.log_softmax(-1)*q).sum(-1)
            crps=(pred.softmax(-1).cumsum(-1)-q.cumsum(-1)).square().sum(-1)
            loss=((ce+.11*crps)*mask).sum()/mask.sum().clip(min=1)
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),3.,error_if_nonfinite=True)
            opt.step();sched.step();measure.append(float(loss.detach()))
            if j==10 and ep==1:print('probe',float(np.mean(measure)),round(time.time()-start,1),flush=True)
        rec=dict(epoch=ep,epochs=a.epochs,loss=float(np.mean(measure)),seconds=round(time.time()-start,2),elapsed=round(time.time()-t0,1))
        print('epoch',rec,flush=True);dump(out/'state.json',rec)
        if ep in [1,4,8,12,a.epochs]:
            torch.save(dict(net=net.state_dict(),epoch=ep,config=cfg),out/f'e{ep}.pt')
            scores={tag:infer(net,v) for tag,v in va.items()};tmp=out/f'e{ep}.tmp.npz';np.savez(tmp,**scores);tmp.replace(out/f'e{ep}.npz')
    print('done',round(time.time()-t0,1),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',default='line-v1');p.add_argument('--seed',type=int,default=6119);p.add_argument('--threads',type=int,default=6)
    p.add_argument('--lr',type=float,default=.002);p.add_argument('--epochs',type=int,default=16);train(p.parse_args())
