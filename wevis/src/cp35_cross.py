"""Rebuild fusion with H2 as a distinct family, before any quality reranking."""
import numpy as np
from cp20_phase45_calibration import xclass_suppress,power_filter
from cp20_area_rerank import rerank_area
from cp20_qfreeze import trace


def filter_h2(h2,ids,cut=.07,power=1.45):
    src=xclass_suppress(h2,ids)[0]
    return power_filter(src,ids,power,cut)


def fuse(leg,tm,cp,h,ids,*,weight=.50,threshold=.70,power=1.45,cut=.07,cpw=.5):
    heads=[leg];weights=[1.5]
    if tm is not None:
        heads.append(power_filter(tm,ids,1.,.013));weights.append(1.)
    if cpw:
        heads.append(power_filter(cp,ids,1.4,.05));weights.append(cpw)
    if weight:
        heads.append(filter_h2(h,ids,cut,power));weights.append(weight)
    result={}
    for n in ids:
        rows=trace([p[n] for p in heads],weights,threshold)
        result[n]=[box for box,_ in rows]
    return rerank_area(result,.05)
