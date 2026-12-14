"""Trainable tri-modal residuals for four WeVisOne streams, plus spatial supervision."""
from __future__ import annotations
from cp32_lora import Grounder,torch,nn,F,processor
from cp32_inputs import text,labels,target,split,SPLIT,sha,SHA,BASE,BUILD,dump
from cp52_cache import fetch,ROOT52,CONF,where
import numpy as np

class SpatialBridge(nn.Module):
    def __init__(self,rank=64):
        super().__init__()
        self.enc=nn.ModuleList([nn.Linear(2048,rank,bias=False) for _ in range(4)])
        self.rgb=nn.Sequential(nn.Conv2d(4*rank,128,1),nn.GroupNorm(8,128),nn.SiLU())
        self.aux=nn.ModuleList([nn.Sequential(nn.Conv2d(4*rank,64,1),nn.GroupNorm(8,64),nn.SiLU()) for _ in range(2)])
        self.gate=nn.Conv2d(256,2,1)
        self.shared=nn.Sequential(nn.Conv2d(256,128,1,bias=False),nn.GroupNorm(8,128),nn.SiLU(),
            nn.Conv2d(128,128,3,padding=1,groups=4,bias=False),nn.GroupNorm(8,128),nn.SiLU())
        self.heat=nn.Conv2d(128,12,1);nn.init.constant_(self.heat.bias,-4.)
        self.mix=nn.ModuleList([nn.Sequential(nn.Linear(128+rank,rank),nn.SiLU(),nn.Linear(rank,2048,bias=False)) for _ in range(4)])
        for m in self.mix:nn.init.zeros_(m[-1].weight)

    def forward(self,features,grids):
        shapes=[(h//2,w//2) for t,h,w in grids.tolist()];count=[h*w for h,w in shapes]
        assert sum(count)==features.shape[1] and len(shapes)==3
        def resize(x,sz):return F.interpolate(x.float(),size=sz,mode='bilinear',align_corners=False).to(x.dtype)
        def grid(x,sz):return x.T.reshape(1,-1,*sz).contiguous()
        xs=[];rms=[]
        for tok,enc in zip(features.unbind(0),self.enc,strict=True):
            scale=tok.float().square().mean(1,keepdim=True).clamp_min(1.e-10).sqrt().to(tok.dtype)
            rms.append(scale);xs.append(enc(tok/scale))
        pieces=torch.cat(xs,1).split(count);v=self.rgb(grid(pieces[0],shapes[0]))
        a=[resize(layer(grid(x,sh)),shapes[0]) for layer,x,sh in zip(self.aux,pieces[1:],shapes[1:],strict=True)]
        gates=self.gate(torch.cat([v,*a],1)).sigmoid()
        if self.training:gates=gates*(torch.rand(1,2,1,1,device=v.device)>.15)
        joint=self.shared(torch.cat([v,a[0]*gates[:,0:1],a[1]*gates[:,1:2]],1));heat=self.heat(joint)
        z=torch.cat([resize(joint,sz).flatten(2)[0].T for sz in shapes]);z=F.dropout(z,p=.12,training=self.training)
        adapted=[]
        for m,tok,x,s in zip(self.mix,features.unbind(0),xs,rms,strict=True):
            delta=m(torch.cat([x,z],1));adapted.append((tok+delta*s).to(tok.dtype))
        return adapted,heat


def spatial_loss(logits,boxes):
    # Gaussian center heatmaps. Small targets each receive one full-strength positive.
    h,w=logits.shape[-2:];y,x=torch.meshgrid(torch.arange(h,device=logits.device),torch.arange(w,device=logits.device),indexing='ij')
    gt=torch.as_tensor(boxes,dtype=torch.float32,device=x.device);c,cx,cy,bw,bh=gt.T
    dx=x[None]-(cx*w).floor()[:,None,None];dy=y[None]-(cy*h).floor()[:,None,None]
    r=.18*torch.minimum(bw*w,bh*h).clamp(2.3,30)
    a=torch.exp(-.5*(dx**2+dy**2)/r[:,None,None].square());heat=torch.zeros_like(logits[0],dtype=torch.float32)
    heat.scatter_reduce_(0,c.long()[:,None,None].expand_as(a),a,reduce='amax',include_self=True)
    z=logits[0].float();p=z.sigmoid();positive=heat==1
    obj=torch.where(positive,F.softplus(-z)*(1-p)**2,F.softplus(z)*p**2*(1-heat)**4)
    return obj.sum()/max(1,len(boxes))

class Native(Grounder):
    def __init__(self,proc,checkpoint=True):
        super().__init__(proc,rank=16,checkpoint=checkpoint)
        self.bridge=SpatialBridge().cuda()

    def prepare(self,features,answer=None,order=None):
        grid=features['grid'];v=features['visual'].to(self.device)
        ids,types,start=text(self.proc,grid,order,answer)
        pos,_=self.mm.get_rope_index(input_ids=ids,mm_token_type_ids=types,image_grid_thw=grid)
        mask=types.bool().cuda();seq=self.embedding(ids).cuda()
        with torch.autocast('cuda',dtype=torch.bfloat16):visual,heat=self.bridge(v,grid)
        seq[mask]=visual[0];self.heatmap=heat
        return dict(inputs_embeds=seq,position_ids=pos.cuda(),visual_pos_masks=mask,deepstack_visual_embeds=visual[1:]),ids[0,start:],start

    def objective(self,features,boxes,answer,order,heat_weight=.04):
        args,truth,start=self.prepare(features,answer,order);labels=self.to_local[truth]
        if (labels<0).any():raise RuntimeError('Illegal tokens')
        out=self.mm.language_model(**args,use_cache=False,return_dict=True)
        logits=F.linear(out.last_hidden_state[0,start-1:-1],self.proj).float();y=labels.cuda();loc=y<=1000
        xy=labels[labels<=1000].reshape(-1,4);wh=xy[:,2:]-xy[:,:2];area=wh.prod(1)
        small=(area<=4000).repeat_interleave(4);assert len(xy)==len(boxes)
        w=torch.full_like(labels,.5,dtype=torch.float32);w[labels==self.none_id]=1.;w[labels<=1000]=torch.where(small,2.,1.5);w=w.to(logits.device)
        nll=-logits.log_softmax(-1);ce=nll.gather(1,y[:,None])[:,0]
        near=nll.gather(1,(y[:,None]+y.new_tensor([-2,-1,1,2])).clamp(0,1000))
        # Limit the cost of a mislabeled coordinate while retaining its gradient.
        near=(near*ce.new_tensor([.1,.4,.4,.1])).sum(1)
        ce=torch.where(loc,ce*.86+.14*near,ce);robust=torch.where(ce>7.,7.+.28*(ce-7.),ce)
        lm=(robust*w).sum()/w.sum();heat=spatial_loss(self.heatmap,boxes)
        return lm+heat_weight*heat,torch.stack([lm.detach(),heat.detach(),ce[loc].mean().detach()])
