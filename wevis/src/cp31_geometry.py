"""NumPy-only conservative SAM geometry and mask reliability adjustments."""
import numpy as np
from cp25_geometry import corners,center


def modify(base,evidence,*,variant=0,amount=.25,pad=.02,quality=0.,gate=True):
    assert base.keys()==evidence.keys()
    out={}
    for n,rows in base.items():
        assert len(rows)==len(evidence[n])
        if not rows:out[n]=[];continue
        a=np.asarray(rows,float).copy()
        z=np.asarray([f if f is not None else [0]*21 for f in evidence[n]],float)
        p=z[:,0].clip(0,1);stab,precision,coverage,overlap=z[:,1:5].T
        d=z[:,5+4*variant:9+4*variant]+np.array([-pad,-pad,pad,pad])
        valid=(coverage>.10)&(precision>.50)&(d.max(1)-d.min(1)<.50)
        w=valid.astype(float)
        if gate:w*=np.clip((p-.40)/.35,0.,1.)*np.clip((stab-.3)/.55,0.,1.)
        shift=amount*w[:,None]*d.clip(-.14,.14)
        box=(corners(a[:,1:5])+np.tile(a[:,3:5],(1,2))*shift).clip(0.,1.)
        moved=center(box);m=(w>0)&(moved[:,2:]>0).all(1)
        a[m,1:5]=moved[m]
        rel=(.5*p+.25*stab+.25*overlap.clip(0,1))
        seen=np.array([f is not None for f in evidence[n]])
        a[seen,5]=np.clip(a[seen,5]*np.exp(quality*(rel[seen]-.65)),1e-6,1.)
        out[n]=a[np.argsort(-a[:,5],kind='stable')].tolist()
    return out
