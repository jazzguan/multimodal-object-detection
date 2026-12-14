"""Fit a shared four-side localizer on real held-out disagreements, never synthetic perturbations."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='2'
import numpy as np
from cp25_geometry import corners,center
from cp30_fusion import iou
from cp34_vote import associates

SIGN=np.array([-1.,-1.,1.,1.])

def encode(a,sources,edge,size,gt=None):
    # All four edges share a single fit. Positive values are outward.
    a=np.asarray(a,float).reshape(-1,6);n=len(a);dims=np.tile(size,2)
    wh=np.tile(a[:,3:5],2);px=wh*dims;box=corners(a[:,1:5])
    sig=np.clip(.022+1.65/px,.022,.15);unit=sig*wh
    broadcast=lambda f:np.broadcast_to(f,(n,4))
    confidence=broadcast(a[:,5:6]); scale=1/(1+(px/70)**1.3)
    xy=box*dims; margin=np.where(SIGN>0,dims-xy,xy)
    sides=np.asarray(edge,float).reshape(n,9)
    refs=[sides[:,:4]];scores=[broadcast(sides[:,8:9])];overlaps=[1/(1+sides[:,4:8]/sig)]
    for src in sources:
        d,s,q,_=associates(a,src)
        refs.append(d);scores.append(broadcast(s[:,None]));overlaps.append(broadcast(q[:,None]))
    z=np.stack([np.clip(r*SIGN/sig,-3,3) for r in refs]);support=np.stack(scores)>0
    mean=z.sum(0)/support.sum(0).clip(1);disagree=np.sqrt((((z-mean)**2)*support).sum(0)/support.sum(0).clip(1))
    X=[broadcast(1.),scale-.5,broadcast([0.,1.,0.,1.])-.5,confidence-.3,(margin<3)*1.,
       np.clip(broadcast(np.log(a[:,3:4]/a[:,4:5])),-2,2)*np.array([1,-1,1,-1])*.25]
    for v,s,q in zip(z,scores,overlaps,strict=True):
        other=np.roll(v,2,axis=1)
        consensus=np.tanh(mean*len(refs)-v)
        X.extend([v, v*(s-.4),v*(q-.65),v*(confidence-.3),v*(scale-.5),v*(1/(1+disagree)-.5),
                  np.tanh(v),v*np.tanh(abs(v))*.5,v*consensus*np.sign(v)*.5,other*.35,other*(s-.4)*.35,
                  np.clip(v,-1,1)*((q<.5)*1.-.5),v*(margin<3)*.5])
    X=np.stack(X,axis=-1).reshape(4*n,-1)
    # Only fit to actual one-to-one matches. No index or target enters the features.
    t=np.zeros((n,4));w=np.zeros(n)
    if gt is not None and len(gt) and n:
        g=np.asarray(gt);ov=iou(a,g)*(a[:,0,None]==g[None,:,0]);tar=corners(g[:,1:5])
        for i,v in enumerate(ov):
            k=v.argmax();score=v[k]
            if score<.45:continue
            t[i]=(tar[k]-box[i])*SIGN/unit[i];w[i]=min(1.,(score-.36)/.30)
            ov[:,k]=0.
    return X,t.ravel(),w.repeat(4),unit*SIGN


def robust_fit(x,y,weight,penalty=110.):
    keep=weight>0;x=x[keep];y=y[keep];weight=weight[keep]
    assert np.isfinite(x).all() and len(y)>500
    reg=penalty*np.eye(x.shape[1]);reg[:6,:6]*=3.
    coef=np.zeros(len(reg))
    for _ in range(9):
        influence=weight/np.sqrt(1.+((y-x@coef)/.72)**2)
        xt=x.T*influence
        coef=np.linalg.solve(xt@x+reg,xt@y)
    return coef


def relocate(rows,shift,amount=1.):
    a=np.array(rows,float).reshape(-1,6);limit=.1*np.tile(a[:,3:5],2)
    c=(corners(a[:,1:5])+np.clip(amount*shift,-limit,limit)).clip(0,1)
    ok=(c[:,2:]>c[:,:2]).all(1);a[ok,1:5]=center(c[ok]);return a.tolist()
