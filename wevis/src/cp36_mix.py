"""Merge four-family WBF coordinates with image-confirmed edge votes.

The official model uses the same matching and fixed mixing rules as held-out
validation. CP24/26 evidence is never attributed to a new, unpaired proposal.
"""
import numpy as np
from cp30_fusion import iou
from cp34_vote import votes,adjust


def associate(current,previous):
    # Score ordered matching. Disallow reuse of an older candidate by two
    # partially overlapping detections from the new WBF output.
    a=np.asarray(current,float).reshape(-1,6);b=np.asarray(previous,float).reshape(-1,6)
    q=iou(a,b)*(a[:,None,0]==b[None,:,0]);pairs=[]
    eligible=q.copy()
    for j,row in enumerate(eligible):
        if row.max(initial=0)<.6:continue
        k=row.argmax();pairs.append((j,int(k),float(row[k])));eligible[:,k]=0.
    return pairs


def prepare(raw,rank,shifts,new,h2,sizes):
    candidate=adjust(rank,votes(rank,h2,shifts),sizes,mode='concur',move=.8)
    records={}
    for n,p in new.items():
        a=np.array(p,float).reshape(-1,6);r=np.array(rank[n],float).reshape(-1,6)
        c=np.array(candidate[n],float).reshape(-1,6)
        assert len(r)==len(raw[n])==len(c) and np.array_equal(c[:,5],r[:,5])
        prev={tuple(row[:5]):row[5] for row in raw[n]}
        patch=np.zeros((len(a),7),float)
        for j,k,s in associate(a,r):
            raw_score=prev[tuple(rank[n][k][:5])]
            patch[j]=[*c[k,1:5],r[k,5],raw_score,s]
        records[n]=patch
    return records


def mix(new,patch,*,move=.6,rank=.4,add=1.):
    out={}
    for n,rows in new.items():
        a=np.array(rows,float).reshape(-1,6);p=patch[n]
        paired=p[:,6]>.0
        if move:
            scale=np.clip((p[:,6]-.6)/.20,0.,1.)
            a[:,1:5]+=move*scale[:,None]*(p[:,:4]-a[:,1:5])
        if rank:
            # Relative score adjustments transfer better across differing
            # numbers of fusion members than an absolute confidence.
            factor=np.clip(p[paired,4]/np.maximum(p[paired,5],1.e-7),.33,3.)
            a[paired,5]*=factor**rank
        if add!=1.:a[~paired,5]*=add
        a[:,5]=np.clip(a[:,5],1.e-6,1.)
        out[n]=sorted(a.tolist(),key=lambda r:-r[5])
    return out
