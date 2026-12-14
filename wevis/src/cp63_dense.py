"""CP63: parallel dense detector. No language decoding, region proposals or DETR queries."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import batched_nms
from cp63_cache import W,H,LEVELS

BINS=18
STRIDES=(8,16,32,64)

def block(cin,cout,k=3,s=1):
    return nn.Sequential(nn.Conv2d(cin,cout,k,s,k//2,bias=False),nn.GroupNorm(16,cout),nn.SiLU())

class Detector(nn.Module):
    def __init__(self,c=96):
        super().__init__()
        self.rgb=nn.ModuleList(block(256,c,1) for _ in range(3))
        self.sensor=nn.Sequential(nn.PixelUnshuffle(4),block(64,64),block(64,64))
        self.gate=nn.Conv2d(c+64,64,1)
        self.detail=block(64,c,1)
        self.up=nn.ModuleList(block(c,c) for _ in range(3))
        self.down=nn.ModuleList(block(c,c,3,2) for _ in range(3))
        self.mix=nn.ModuleList(block(c,c) for _ in range(3))
        self.cat=nn.Sequential(block(c,c),block(c,c),nn.Conv2d(c,12,3,padding=1))
        self.geom=nn.Sequential(block(c,c),block(c,c),nn.Conv2d(c,4*BINS,3,padding=1))
        for layer in (self.cat[-1],self.geom[-1]):nn.init.normal_(layer.weight,std=.01)
        nn.init.constant_(self.cat[-1].bias,-4.6)
        bins=torch.arange(BINS).float()-1
        with torch.no_grad():self.geom[-1].bias.copy_((-abs(bins-3.)*.68).repeat(4))
        self.register_buffer('bins',bins)
        centers=[];starts=[];dims=[]
        for step in STRIDES:
            w,h=(W+step-1)//step,(H+step-1)//step
            y,x=torch.meshgrid(torch.arange(h),torch.arange(w),indexing='ij')
            starts.append(sum(map(len,centers)));dims.append((w,h))
            centers.append(torch.stack((x+.5,y+.5,torch.full_like(x,step)),2).reshape(-1,3))
        self.register_buffer('grid',torch.cat(centers))
        self.register_buffer('starts',torch.tensor(starts))
        self.register_buffer('dims',torch.tensor(dims))
        self.register_buffer('strides',torch.tensor(STRIDES).float())
        self.register_buffer('offsets',torch.cartesian_prod(torch.arange(-2,3),torch.arange(-2,3)))
        self.register_buffer('size',torch.tensor([W,H,W,H]).float())

    def forward(self,batch):
        x=[]
        for j,m in enumerate(self.rgb):
            v=batch[f'p{j}'].float()*batch[f's{j}']
            x.append(m(F.dropout2d(v,.07,self.training).contiguous(memory_format=torch.channels_last)))
        a=batch['aux'].float()/255.
        a=(a-a.mean((2,3),keepdim=True))/(a.std((2,3),keepdim=True)+.07)
        if self.training:
            keep=(torch.rand(len(a),3,1,1,device=a.device)>.16).float()
            a=a*keep[:,[0,1,2,2]]*(.8+.4*torch.rand_like(keep[:,[0,1,2,2]]))
        a=self.sensor(a.contiguous(memory_format=torch.channels_last))
        x[0]=x[0]+self.detail(a*self.gate(torch.cat([x[0],a],1)).sigmoid())
        for j in (2,1,0):
            if j<2:x[j]=x[j]+F.interpolate(x[j+1],size=x[j].shape[-2:],mode='nearest')
            x[j]=self.up[j](x[j])
        for j in range(3):
            v=self.down[j](x[j]);v=self.mix[j](v+x[j+1] if j<2 else v)
            if j==2:x.append(v)
            else:x[j+1]=v
        def flatten(head):return torch.cat([head(v).flatten(2).transpose(1,2) for v in x],1)
        return flatten(self.cat).float(),flatten(self.geom).float().reshape(len(a),-1,4,BINS)

    def boxes(self,r,idx):
        z=r.softmax(-1)@self.bins;g=self.grid[idx];c=g[...,:2]
        return torch.cat([c-z[...,:2],c+z[...,2:]],-1)*g[...,2:3]

    @torch.no_grad()
    def assign(self,logits,dist,gt):
        # Local 5x5 windows per level. Nearest cell remains eligible even for a subcell box.
        b,category=gt[:,:2].long().T;wh=gt[:,4:6]*self.size[:2];xy=gt[:,2:4]*self.size[:2]
        target=torch.cat((xy-wh*.5,xy+wh*.5),1)
        cell=xy[:,None,:]/self.strides[None,:,None]
        ij=cell.long()[:,:,None,:]+self.offsets
        valid=((ij>=0)&(ij<self.dims[:,None,:])).all(-1)
        ix=(ij[...,0]+ij[...,1]*self.dims[:,0,None]+self.starts[:,None]).flatten(1).clamp(0,len(self.grid)-1)
        grid=self.grid[ix];stride=grid[...,2:3];d=(grid[...,:2]*stride-xy[:,None,:])/stride
        extent=wh[:,None,:]/stride
        inside=(d.abs()<=torch.minimum(.5*extent+.20,extent.new_tensor(2.1)).clamp_min(.51)).all(-1)
        radius=extent.amax(-1);ok=valid.flatten(1)&inside&((radius<=23)|(stride[...,0]==64))&((radius>=3)|(stride[...,0]==8))
        pred=self.boxes(dist[b[:,None],ix],ix);iou,_=quality(pred,target[:,None])
        prob=logits[b[:,None],ix,category[:,None]].sigmoid()
        cost=(iou+.08).pow(3.)*prob.sqrt()*torch.exp(-.30*d.square().sum(-1)-.9*torch.log2((radius/7.).clamp_min(.05)).square())
        cost=cost.masked_fill(~ok,0.);v,j=cost.topk(9,1);ids=ix.gather(1,j)
        # Conflict resolution: at most one annotation for a feature position.
        flat=b[:,None]*logits.shape[1]+ids
        winner=torch.zeros(logits.shape[:2],device=gt.device).flatten()
        winner.scatter_reduce_(0,flat.flatten(),v.flatten(),'amax')
        pos=(v==winner[flat])&(v>0)&(v>=v[:,:1]*.045)
        row,col=pos.nonzero(as_tuple=True);anchor=ids[row,col]
        return b[row],anchor,category[row],target[row],(v[row,col]/v[row,0].clamp_min(1e-14)).sqrt()

    def loss(self,pair,gt):
        logits,dist=pair
        bi,ix,cls,boxes,align=self.assign(logits,dist,gt)
        r=dist[bi,ix];coords=self.boxes(r,ix);iou,giou=quality(coords,boxes)
        grid=self.grid[ix];xy=grid[:,:2];gtbox=boxes/grid[:,2:3]
        t=torch.cat((xy-gtbox[:,:2],gtbox[:,2:]-xy),1).clamp(-1,15.99)+1
        lo=t.long();u=t-lo;lp=-r.log_softmax(-1)
        dfl=(lp.gather(-1,lo[...,None]).squeeze(-1)*(1-u)+lp.gather(-1,(lo+1)[...,None]).squeeze(-1)*u).mean(1)
        label=(.25+.75*iou.detach())*(.70+.30*align)
        conf=logits[bi,ix,cls];negative=F.softplus(logits)*logits.sigmoid().square()
        # Temper gradients from high-scoring background, some of which may be unlabeled.
        neg=(negative/(1+.18*negative.detach()));neg[bi,ix,cls]=0.
        positive=F.binary_cross_entropy_with_logits(conf,label,reduction='none')
        norm=label.sum().clamp_min(1.)
        cat=(positive.mul(label).sum()+.6*neg.sum())/norm
        loc=((2.5*(1-giou)+.48*dfl)*label).sum()/norm
        return cat+loc,torch.stack([cat.detach(),loc.detach(),iou.detach().sum()/max(1,len(iou))])

    @torch.no_grad()
    def detect(self,pair):
        logits,dist=pair;sc,indices=logits.flatten(1).topk(1500);sc=sc.sigmoid()
        anchor=indices//12;cat=indices%12
        box=self.boxes(dist[torch.arange(len(logits),device=dist.device)[:,None],anchor],anchor)
        box=(box/self.size).clamp(0.,1.);outputs=[]
        for z,s,c in zip(box,sc,cat):
            valid=(z[:,2:]>z[:,:2]).all(1);z,s,c=z[valid],s[valid],c[valid]
            keep=batched_nms(z,s,c,.60)[:100];z=z[keep]
            outputs.append(torch.cat((c[keep,None],.5*(z[:,:2]+z[:,2:]),z[:,2:]-z[:,:2],s[keep,None]),1))
        return [v.cpu().tolist() for v in outputs]


def quality(x,y):
    def area(z):return (z[...,2:]-z[...,:2]).clamp_min(0).prod(-1)
    inside=(torch.minimum(x[...,2:],y[...,2:])-torch.maximum(x[...,:2],y[...,:2])).clamp_min(0).prod(-1)
    union=(area(x)+area(y)-inside).clamp_min(1.e-6)
    hull=(torch.maximum(x[...,2:],y[...,2:])-torch.minimum(x[...,:2],y[...,:2])).prod(-1).clamp_min(1.e-6)
    iou=inside/union
    return iou,iou-(hull-union)/hull
