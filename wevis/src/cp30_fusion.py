"""Numpy-only admission and corroboration of a detector added after CP24."""
import numpy as np
from cp25_geometry import corners,center


def iou(a,b):
    xy=corners(a[:,1:5]);zz=corners(b[:,1:5]);sizes=a[:,3]*a[:,4];other=b[:,3]*b[:,4]
    inter=np.maximum(0,np.minimum(xy[:,None,2:],zz[None,:,2:])-np.maximum(xy[:,None,:2],zz[None,:,:2])).prod(2)
    return inter/(sizes[:,None]+other[None]-inter).clip(1e-12)


def merge_image(prior,extra,weight=.22,confidence=.22,add=.35,threshold=.52):
    base=np.array(prior,float).reshape(-1,6);q=np.array(extra,float).reshape(-1,6)
    same=base[:,0,None]==q[None,:,0];pair=iou(base,q);sim=pair*same
    priority=sim*(q[None,:,5]+.05)**.5
    used=np.zeros(len(q),bool);admit=[]
    for j,row in enumerate(base):
        allowed=(sim[j]>=threshold)&(~used)
        if allowed.any():
            k=np.argmax(priority[j]*allowed);used[k]=True
            score=q[k,5];factor=min(1.,score/.45)*min(1.,sim[j,k]/.70)
            row[1:5]+=weight*factor*(q[k,1:5]-row[1:5])
            row[5]+=confidence*(.75+.25*sim[j,k])*score*(1.-row[5])
    if add:
        own=iou(q,q)*(q[:,0,None]==q[None,:,0])
        seen=np.tril(own,-1).max(1,initial=0)
        for k,row in enumerate(q):
            if used[k] or row[5]<.045 or seen[k]>.5 or sim[:,k].max(initial=0)>.42:continue
            other=(pair[:,k]*(~same[:,k])*base[:,5]).max(initial=0)
            v=add*row[5]*(1.-.8*other)
            if v>.01:admit.append([*row[:5],v])
    return sorted([*base.tolist(),*admit],key=lambda r:-r[5])[:100]


def merge(prior,extra,**kwargs):
    return {k:merge_image(rows,extra[k],**kwargs) for k,rows in prior.items()}
