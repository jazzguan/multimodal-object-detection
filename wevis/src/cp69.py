"""Shared robust edge regression from an independent H2 detection, with a null vote for unmatched boxes."""
from cp68 import np, boxes, overlap


def corners(a):
    return np.c_[a[:,1:3]-.5*a[:,3:5],a[:,1:3]+.5*a[:,3:5]]


def encode(a,size,aux,gt=None):
    b=boxes(aux)
    b=np.vstack([b,np.zeros(6)])
    match=overlap(a,b)*(a[:,None,0]==b[:,0])
    ind=np.arange(len(a))
    j=(match*(b[:,5]+.05)**.35).argmax(1)
    ov=match[ind,j]
    prev=np.maximum.accumulate(np.vstack([np.zeros(len(b)),match]),0)[ind,j]
    ok=(ov>.50)&(prev<np.maximum(ov-.18,.43))&(b[j,5]>.04)
    side=np.tile(a[:,3:5],2).clip(1e-6)
    pix=side*np.tile(size,2)
    direction=np.array([-1.,-1.,1.,1.])
    scale=(.024+1.25/pix).clip(.025,.12)
    unit=scale*side*direction
    coords=corners(a)
    d=((corners(b[j])-coords)/unit).clip(-4,4)
    opposite=np.roll(d,2,axis=1)
    edge=np.where(direction>0,1-coords,coords)
    s=a[:,5,None]
    t=b[j,5,None]
    q=ov[:,None]
    small=1/(1+(pix/48.)**1.4)
    common=[np.ones_like(d),small-.5,(s-.3)+0*d,(t-.3)+0*d,(q-.7)+0*d,
            (edge*np.tile(size,2)<4)*1.,np.array([-.5,.5,-.5,.5])+0*d]
    x=np.stack([*common,*[d*z for z in common],np.tanh(d),opposite,.5*d*abs(d),d*np.sign(opposite),np.tanh(opposite)],2)
    if gt is None:
        return x,unit,ok
    target=np.zeros_like(d)
    weight=np.zeros_like(d)
    if len(gt):
        m=overlap(a,gt)*(a[:,None,0]==gt[:,0])
        tg=corners(gt)
        for i,r in enumerate(m):
            k=r.argmax()
            if r[k]<.48:
                continue
            if ok[i]:
                target[i]=(tg[k]-coords[i])/unit[i]
                weight[i]=min(1.,(r[k]-.4)/.3)
            m[:,k]=0.
    return x.reshape(-1,x.shape[-1]),target.ravel(),weight.ravel()


def relocate(a,encoded,beta,fraction,classes=None):
    x,unit,ok=encoded
    if classes is not None:
        ok=ok&np.isin(a[:,0],classes)
    shift=(x@np.array(beta))*unit*fraction
    cap=.07*np.tile(a[:,3:5],2)
    z=(corners(a)+np.clip(shift,-cap,cap)).clip(0,1)
    ok&=(z[:,2:]>z[:,:2]).all(1)
    out=a.copy()
    out[ok,1:3]=(z[ok,:2]+z[ok,2:])/2
    out[ok,3:5]=z[ok,2:]-z[ok,:2]
    return out.tolist()
