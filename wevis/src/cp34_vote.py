"""Agreement-gated box correction. No test-label fitting or candidate growth."""
import numpy as np
from cp30_fusion import iou
from cp25_geometry import corners,center


def associates(rows,other):
    a=np.array(rows,float).reshape(-1,6); b=np.array(other,float).reshape(-1,6)
    if not len(b):return np.zeros((len(a),4)),np.zeros(len(a)),np.zeros(len(a)),np.zeros(len(a),int)
    ov=iou(a,b)*(a[:,None,0]==b[None,:,0])
    score=ov*np.power(.018+b[None,:,5],.42)
    j=score.argmax(1);k=np.arange(len(a));q=ov[k,j]
    # Proposals already assigned to a better, earlier prior must not rescue a duplicate.
    unique=(np.maximum.accumulate(np.vstack([np.zeros(len(b)),ov]),0)[k,j]<np.maximum(.42,q-.20))
    reliable=(q>.39)&unique
    delta=(corners(b[j,1:5])-corners(a[:,1:5]))/np.tile(a[:,3:5],(1,2)).clip(1e-7)
    return delta.clip(-.22,.22)*reliable[:,None],b[j,5]*reliable,q,j


def votes(prior,other,shifts=None):
    result={}
    for n,rows in prior.items():
        if not rows:result[n]=[];continue
        a=np.asarray(rows,float)
        d,s,q,_=associates(a,other[n])
        # Match quality, detector strength, relative localization conflict.
        strength=np.minimum(1.,s/.45)*np.minimum(1.,q/.72)
        quality=s*np.maximum(0.,q-.35)/.65
        if shifts is None:ref=np.zeros_like(d);sd=ref;qual=np.ones(len(rows))
        else:
            data=np.asarray(shifts[n]);ref=data[:,:4];sd=data[:,4:8];qual=data[:,8]
            assert len(ref)==len(rows)
        result[n]=np.column_stack([d,strength,quality,ref,sd,qual,s,q]).tolist()
    return result


def adjust(prior,evidence,sizes,*,mode='concur',move=.3,rerank=0.,edge=0.,verify=0.,protect=.0):
    pred={}
    for n,rows in prior.items():
        if not rows:pred[n]=[];continue
        a=np.array(rows,float);signal=np.array(evidence[n]);d=signal[:,:4];strength=signal[:,4,None]
        quality=signal[:,5];ref=signal[:,6:10];sd=signal[:,10:14];qual=signal[:,14]
        wh=np.tile(a[:,3:5],(1,2));pixels=wh*np.tile(sizes[n],2)
        mid=1/(1+(pixels/78.)**1.5);unc=(.08/(.008+sd)).clip(.25,1.)
        if mode=='plain':delta=move*strength*d
        elif mode=='small':delta=move*strength*d*(.2+.8*mid)
        elif mode=='concur':
            # Correct only when local image evidence and H2 agree on the direction.
            agreement=(d*ref>0)*np.minimum(abs(d),abs(ref)*2.5)
            delta=move*strength*unc*agreement*np.sign(d)
        elif mode=='both':
            delta=move*strength*unc*d*(.25+.75*(ref*d>0))
        else:raise ValueError(mode)
        delta+=edge*unc*mid*ref.clip(-.18,.18)
        delta*=1-protect*np.clip((a[:,5:6]-.4)*2.,0.,1.)
        xy=(corners(a[:,1:5])+wh*delta.clip(-.13,.13)).clip(0,1)
        safe=(xy[:,2:]>xy[:,:2]).all(1)
        a[safe,1:5]=center(xy[safe]);a[:,5]=np.clip(a[:,5]*np.exp(rerank*quality+verify*(qual-1)),1.e-6,1.)
        pred[n]=sorted(a.tolist(),key=lambda r:-r[5])
    return pred
