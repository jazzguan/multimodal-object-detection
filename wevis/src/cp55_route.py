"""Class-specific transfer between two frozen multimodal ensembles, retaining the prior set."""
import numpy as np
from cp36_mix import associate

# Categories with both sufficient support and stable improvements on both controls.
ROUTE={'coordinate':[0,2,4,5,6,8],'confidence':[0,2,4,5,6]}


def transfer(previous,extra,route=ROUTE):
    out={};position=set(route['coordinate']);score=set(route['confidence'])
    assert set(previous)==set(extra)
    for n,prior in previous.items():
        a=np.array(prior,float).reshape(-1,6);b=np.array(extra[n],float).reshape(-1,6)
        for j,k,_ in associate(b,a):
            c=int(a[k,0]);assert c==b[j,0]
            if c in position:a[k,1:5]=b[j,1:5]
            if c in score:a[k,5]=b[j,5]
        assert len(prior)==len(a)<=100 and np.isfinite(a).all()
        out[n]=sorted(a.tolist(),key=lambda r:-r[5])
    return out
