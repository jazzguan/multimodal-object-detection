"""Region semantic quality modelling. Fit completely outside the evaluation scenes."""
import numpy as np, torch, argparse, time
from torch import nn
from torch.nn import functional as F
from cp49_features import D,BUILD,read,groups,truth,sha,dump,arr
from cp22_data import SPLIT,split
from pool_metrics import map_on


class Evidence(nn.Module):
    def __init__(self):
        super().__init__();self.proj=nn.Parameter(torch.empty(12,2048,80))
        nn.init.normal_(self.proj,std=.018);self.norm=nn.LayerNorm(80)
        self.layer=nn.Sequential(nn.Linear(80*12,320),nn.BatchNorm1d(320),nn.SiLU(),nn.Dropout(.25),nn.Linear(320,192),nn.BatchNorm1d(192),nn.SiLU())
        self.sem=nn.Linear(192,13);self.cond=nn.Embedding(12,32)
        self.score=nn.Sequential(nn.Linear(192+32+6+3,128),nn.BatchNorm1d(128),nn.SiLU(),nn.Dropout(.22),nn.Linear(128,4))

    def forward(self,x,c,geo):
        x=F.dropout(x,.28,self.training);v=torch.bmm(x.transpose(0,1),self.proj).transpose(0,1)
        v=self.norm(v)
        if self.training:
            drop=torch.rand(len(v),12,1,device=x.device);v=v*(drop>.11)
        z=self.layer(v.flatten(1));sem=self.sem(z)
        match=sem.gather(1,c[:,None]);bg=sem[:,12:13];alt=sem[:,:12].amax(1,keepdim=True)
        score=self.score(torch.cat([z,self.cond(c),geo,match,bg,alt],1))
        return sem,score


def bank(tag):
    path=D/f'{tag}-bank.npz';d=np.load(path,allow_pickle=False);b=d['rows'];ids=d['names'].tolist();c=b[:,0].astype('i8');assert np.max(c)<12
    geo=np.c_[b[:,1:3]*2-1,np.log(b[:,3:5]*20).clip(-4,4), np.minimum(b[:,1:3]-.5*b[:,3:5],1-b[:,1:3]-.5*b[:,3:5])*2]
    out=dict(tag=tag,c=torch.as_tensor(c,device='cuda'),g=torch.as_tensor(geo,dtype=torch.float32,device='cuda'),names=ids,counts=d['counts'],b=b,key=str(d['key']))
    out['x']=torch.as_tensor(d['x'],device='cuda',dtype=torch.float16)
    if tag=='fit':
        t=d['target'];out['y']=torch.as_tensor(t[:,0],device='cuda',dtype=torch.long);q=t[:,1];out['q']=torch.as_tensor(np.c_[np.clip((q-.38)/.20,0,1),np.clip((q-.48)*2,0,1),np.clip((q-.64)/.21,0,1),np.clip((q-.77)/.18,0,1)],device='cuda',dtype=torch.float32)
        out['w']=torch.as_tensor(np.where(t[:,3]>.5,.52,np.where(t[:,2]<.22,.78,1.)),device='cuda',dtype=torch.float32)
        assert set(ids)==set(split()[1])
    return out


def scale(x,r):return ((x.float()-r[0])/r[1]).clamp(-5,5)


def normalization(x):
    v=x[::4].float();sd,mu=torch.std_mean(v,dim=0,correction=0);return mu,sd.clamp_min(.002)


@torch.inference_mode()
def predict(net,d,r):
    net.eval();res=[]
    for j in range(0,len(d['b']),768):
        s=slice(j,j+768);c=d['c'][s]
        with torch.autocast('cuda',dtype=torch.bfloat16):logits,quality=net(scale(d['x'][s],r),c,d['g'][s])
        v=(logits.float()/1.45).softmax(1);res.append(torch.cat([quality.float().sigmoid(),v.gather(1,c[:,None]),v[:,12:],v[:,:12].amax(1,keepdim=True)],1).cpu().numpy())
    return np.vstack(res)


def train(a):
    torch.set_num_threads(3);torch.manual_seed(a.seed);start=time.time();root=D/a.name;root.mkdir(exist_ok=True)
    d=bank('fit');norm=normalization(d['x']);va=[bank(t) for t in ['two400','three53','strong','strong53']]
    assert all(not set(d['names'])&set(v['names']) for v in va)
    model=Evidence().cuda();opt=torch.optim.AdamW(model.parameters(),lr=.0016,weight_decay=.08,fused=True)
    n=len(d['c']);total=(n//512)*a.epochs
    scheduler=torch.optim.lr_scheduler.OneCycleLR(opt,.0016,total_steps=total,pct_start=.10,div_factor=10,final_div_factor=7)
    weight=torch.bincount(d['y']).float().clamp_min(1).pow(-.28);weight=weight/weight.mean();weight[-1]*=.45
    tags=[v['tag'] for v in va];cfg=dict(seed=a.seed,epochs=a.epochs,version=sha(__file__),bank=d['key'],split=sha(SPLIT));dump(root/'config.json',cfg)
    print('fit',n,'valid',[len(v['b']) for v in va],round(torch.cuda.max_memory_allocated()/2**20),flush=True)
    for ep in range(1,a.epochs+1):
        model.train();losses=[]
        for s in torch.randperm(n,device='cuda')[:n//512*512].split(512):
            x=scale(d['x'][s],norm);c=d['c'][s];geo=d['g'][s];opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                sem,z=model(x,c,geo);ce=F.cross_entropy(sem,d['y'][s],weight=weight,label_smoothing=.005)
                q=F.binary_cross_entropy_with_logits(z,d['q'][s],reduction='none').mean(1);loss=ce*.44+(d['w'][s]*q).mean()
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True);opt.step();scheduler.step();losses.append(loss.detach())
        if ep in {2,5,9,14,a.epochs}:
            torch.save(dict(state=model.state_dict(),cfg=cfg,epoch=ep,norm=norm),root/f'e{ep}.pt')
            vs={v['tag']:predict(model,v,norm) for v in va};np.savez(root/f'votes-e{ep}.npz',**vs)
            print('e',ep,round(float(torch.stack(losses).mean()),4),round(time.time()-start,1),round(torch.cuda.max_memory_allocated()/2**20),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--epochs',type=int,default=18);parser.add_argument('--seed',type=int,default=4917);parser.add_argument('--name',default='semantic-v1');train(parser.parse_args())
