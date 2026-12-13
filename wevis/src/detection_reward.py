"""Verifiable grounding reward on original training annotations."""
import re

import numpy as np
from scipy.optimize import linear_sum_assignment

from compare_vlm import parse_wevis
from data import CLASS_NAMES
from metrics import _corners


def pair_iou(boxes, truth):
    a,b=_corners(boxes),_corners(truth)
    left=np.maximum(a[:,None,:2],b[None,:,:2])
    right=np.minimum(a[:,None,2:],b[None,:,2:])
    intersection=np.maximum(0,right-left).prod(axis=2)
    union=(a[:,2:]-a[:,:2]).prod(axis=1)[:,None]+(b[:,2:]-b[:,:2]).prod(axis=1)-intersection
    return np.divide(intersection,union,out=np.zeros_like(intersection),where=union>0)


def reward(raw, truth, recall_friendly=False):
    try:
        boxes,_,_,rejected=parse_wevis(raw,[])
    except ValueError:
        return -1.,dict(format=0.,boxes=0,f1=0.,precision75=0.)
    pred=np.asarray(boxes).reshape(-1,6)
    truth=np.asarray(truth).reshape(-1,5)
    body=r"(?:none|(?:<\d{1,4}>){4}(?:\s*,\s*(?:<\d{1,4}>){4})*)"
    grammar=r"\s*,\s*".join("<ref>"+re.escape(cls)+"</ref>\\s*<box>"+body+"</box>" for cls in CLASS_NAMES)
    valid=float(not rejected and re.fullmatch(grammar,raw.strip().rstrip(".")) is not None)
    overlap=pair_iou(pred,truth)
    overlap*=pred[:,0,None]==truth[:,0]
    f1=[]
    precision75=0.
    for level in np.arange(50,100,5)/100:
        qualified=overlap>=level
        # Award a match before using IoU as a tie breaker.
        idx,jdx=linear_sum_assignment(qualified*(1+min(overlap.shape))+overlap,maximize=True)
        tp=int(qualified[idx,jdx].sum())
        f1.append(2*tp/(len(pred)+len(truth)) if len(pred)+len(truth) else 1.)
        if level==0.75:
            precision75=tp/max(1,len(pred))
    quality=float(np.average(f1,weights=[1]*5+[2]*5))
    duplicates=np.tril((pair_iou(pred,pred)>=0.85) & (pred[:,None,0]==pred[None,:,0]),k=-1).any(axis=1).sum()
    extra=max(0,len(pred)-len(truth))/max(1,len(pred))
    if recall_friendly:
        quality = .85*quality + .15*f1[5]
    score=quality + 0.12*valid - 0.15*duplicates/max(1,len(pred)) - (0. if recall_friendly else .12)*extra
    return float(score),dict(format=valid,boxes=len(pred),f1=quality,precision75=precision75)
