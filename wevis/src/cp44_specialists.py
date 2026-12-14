"""Specialists operate only on the categories they were validated for."""
import numpy as np
from cp43_fuse import merge,pool


def combine(prior,registered,local,*,sign=True,light=True,uav=True,score=True,add=True):
    rows=[]
    for n,r in enumerate(prior):
        if r[0] in (4,8):continue
        if r[0]==10 and uav and local is not None:
            z=local[n];assert z[0]==10 and abs(r[5]-z[5])<1.e-6
            r=[10,*((np.array(r[1:5])+np.array(z[1:5]))*.5).tolist(),r[5]]
        rows.append(r)
    for c in [4,8]:
        p=[r for r in prior if r[0]==c]
        if (c==4 and sign) or (c==8 and light):
            p=merge(p,registered,move=.4 if c==8 else 0.,rank=.25 if score else 0.,add=.16 if c==8 and add else 0.,classes=[c])
        rows.extend(p)
    return sorted(rows,key=lambda r:-r[5])[:100]


def lookup(rows,proposals):
    if proposals is None:return None
    byid={};ix=[j for j,r in enumerate(rows) if r[0]==10]
    for j,v in zip(ix,proposals,strict=True):byid[j]=v
    return byid
