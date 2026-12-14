"""Robustly pool scene-supported instance detections and combine with a frozen prior."""
import numpy as np
from cp30_fusion import iou
from cp25_geometry import corners,center


def pool(evidence):
    rows=[]
    for idx,refs in enumerate(evidence):
        for r in refs:
            b=np.asarray(r['b']);z=np.asarray(r['aligned']);e=r['e']
            score=.45*e[4]+.25*e[5]+.15*e[6]+.15*r['raw']-.16*e[7]
            if score<.48:continue
            alpha=np.clip(.25+1.6*(e[4]-.6),.25,.85)
            box=b+alpha*(z-b)
            if min(box[3:])<=0:continue
            w=(.2+.8*min(1.,r['local']/10))*(.8+.2*r['sim'])
            rows.append([*box,score,idx,w])
    a=np.array(rows).reshape(-1,8);out=[]
    while len(a):
        j=(a[:,5]*a[:,7]**.22).argmax();ov=iou(a[j:j+1],a)[0]*(a[:,0]==a[j,0]);sel=ov>.48
        matched=a[sel];matched=matched[np.argsort(-matched[:,5])];q=matched[np.unique(matched[:,6],return_index=True)[1]]
        a=a[~sel];w=q[:,5]**4*q[:,7]
        b=np.average(q[:,1:5],axis=0,weights=w);spread=np.abs((q[:,1:5]-b)/np.tile(b[2:],2)).mean(1)
        w=w/(1+(spread/.08)**2);b=np.average(q[:,1:5],axis=0,weights=w)
        b=center(corners(b[None]).clip(0,1))[0];conf=np.average(q[:,5],weights=w)
        strength=(.68+.32*np.tanh(.55*(len(q)-1)))*np.clip((conf-.43)/.48,.01,1.)*np.average(q[:,7],weights=w)**.25
        strength*=np.exp(-2.*np.average(spread,weights=w))
        out.append([q[0,0],*b,strength])
    return sorted(out,key=lambda r:-r[5])[:100]


def merge(prior,extra,move=.4,rank=.25,add=.16,classes=None):
    q=np.array(prior,float).reshape(-1,6);p=np.array(extra,float).reshape(-1,6)
    if classes is not None:p=p[np.isin(p[:,0],classes)]
    if not len(p):return prior
    ov=iou(q,p)*(q[:,None,0]==p[None,:,0]);free=np.ones(len(p),bool);bonus=[]
    for j,r in enumerate(q):
        good=(ov[j]>=.4)&free
        if not good.any():continue
        k=np.argmax(good*ov[j]*(.15+p[:,5])**.55);free[k]=False
        conf=min(1.,p[k,5]/.75)*min(1.,ov[j,k]/.72)
        r[1:5]+=move*conf*(p[k,1:5]-r[1:5]);r[5]+=rank*conf*(1.-r[5])
    if add:
        for r in p[free&(ov.max(0,initial=0)<.35)&(p[:,5]>.30)]:bonus.append([*r[:5],r[5]*add])
    return sorted([*q.tolist(),*bonus],key=lambda r:-r[5])[:100]
