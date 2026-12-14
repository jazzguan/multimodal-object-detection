"""Evidence from an independently generated VLM sequence, anchored to the existing candidates."""
import numpy as np
from cp30_fusion import iou
from cp25_geometry import corners,center


def adapt(prior,views):
    # Give each view one vote per object. Two overlapping people cannot share a vote.
    a=np.asarray(prior,dtype=float).reshape(-1,6);b=corners(a[:,1:5]);n=len(a)
    wh=np.tile(a[:,3:5],(1,2)).clip(1e-6);vote=np.zeros((n,len(views),4));rel=np.zeros((n,len(views)))
    for j,rows in enumerate(views):
        q=np.asarray(rows,float).reshape(-1,6)
        if not len(q) or not len(a):continue
        ov=iou(a,q)*(a[:,None,0]==q[None,:,0]);xy=corners(q[:,1:5])
        merit=ov*(a[:,5:6]+.04)**.16*(q[None,:,5]+.05)**.22
        u,v=np.nonzero(ov>.50);ids=np.argsort(-merit[u,v],kind='stable');used=set()
        for i,k in zip(u[ids],v[ids],strict=True):
            if rel[i,j] or k in used:continue
            used.add(k);vote[i,j]=(xy[k]-b[i])/wh[i]
            rel[i,j]=min(1.,q[k,5]/.29)*min(1.,(ov[i,k]-.40)/.36)
    mass=rel.sum(1);mu=(rel[:,:,None]*vote).sum(1)/mass[:,None].clip(.001)
    spread=(rel[:,:,None]*np.abs(vote-mu[:,None])).sum(1)/mass[:,None].clip(.001)
    reliability=mass/max(len(views),1)
    move=mu.clip(-.12,.12)*wh*.25*reliability[:,None]/(1+spread/.045)
    rank=.30*reliability*(1.-np.minimum(.6,spread.mean(1)/.10))
    return move,rank


def apply(rows,adjustment,loc=True,rank=True):
    a=np.array(rows,dtype=float).reshape(-1,6);move,bonus=adjustment
    if loc:
        z=(corners(a[:,1:5])+move).clip(0,1);ok=(z[:,2:]>z[:,:2]).all(1)&np.any(move!=0,axis=1)
        a[ok,1:5]=center(z[ok])
    if rank:
        s=a[:,5];m=np.exp(bonus);a[:,5]=s*m/(1+s*(m-1))
    return sorted(a.tolist(),key=lambda r:-r[5])
