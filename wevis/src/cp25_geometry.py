"""NumPy only: apply externally trained edge votes to the fixed #47 boxes."""
import numpy as np


def corners(x):
    return np.c_[x[:,:2]-.5*x[:,2:4],x[:,:2]+.5*x[:,2:4]]


def center(x):
    return np.c_[(x[:,:2]+x[:,2:4])*.5,x[:,2:4]-x[:,:2]]


def adjust(p,sizes,geometry,*,mode='flat',amount=.5,quality=0.,risk=False):
    out={}
    for name in sorted(p):
        if not p[name]:out[name]=[];continue
        r=np.array(p[name],dtype=float); d=np.array(geometry[name],dtype=float)
        assert d.shape==(len(r),9) and np.isfinite(d).all()
        wh=np.tile(r[:,3:5],(1,2));dims=wh*np.tile(sizes[name],2)
        if mode=='area':length=(dims[:,0:1]*dims[:,1:2])**.5
        elif mode=='axis':length=dims
        elif mode=='flat':length=None
        else:raise ValueError(mode)
        gain=amount if length is None else amount/(1.+(length/82.)**1.65)
        if risk:gain=gain*np.clip(.085/(d[:,4:8]+.008),.22,1.)
        xy=(corners(r[:,1:5])+wh*d[:,:4].clip(-.20,.20)*gain).clip(0,1)
        valid=(xy[:,2:]>xy[:,:2]).all(1)
        r[valid,1:5]=center(xy[valid])
        r[:,5]=np.clip(r[:,5]*np.exp(quality*(d[:,8]-1)),1e-6,1.)
        assert np.isfinite(r).all()
        out[name]=sorted(r.tolist(),key=lambda v:-v[5])
    return out


def average(items):
    return {n:np.mean([np.array(d[n],float).reshape(-1,9) for d in items],axis=0).tolist() for n in sorted(items[0])}
