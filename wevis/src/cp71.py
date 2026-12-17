"""Retain shifts only when an image-based strip and an independent detector agree."""
import numpy as np


def corners(a):
    return np.c_[a[:,1:3]-.5*a[:,3:5],a[:,1:3]+.5*a[:,3:5]]


def agree(rows,det,strip,mode):
    if not rows:
        return []
    a,b,c=[np.array(sorted(v,key=lambda r:-r[5]),float) for v in (rows,det,strip)]
    assert np.array_equal(a[:,[0,5]],b[:,[0,5]]) and np.array_equal(a[:,[0,5]],c[:,[0,5]])
    u=corners(a)
    x=corners(b)-u
    y=corners(c)-u
    consensus=x*y>0
    if mode=='vote':
        d=x
    elif mode=='avg':
        d=.5*(x+y)
    elif mode=='limited':
        d=np.sign(x)*np.minimum(abs(x),abs(y))
    elif mode=='three':
        consensus&=consensus.sum(1,keepdims=True)>=3
        d=x
    else:
        raise ValueError(mode)
    z=u+np.where(consensus,d,0)
    a[:,1:3]=.5*(z[:,2:]+z[:,:2])
    a[:,3:5]=z[:,2:]-z[:,:2]
    return a.tolist()


def evaluate_all():
    from cp45_panels import truth,read,evaluate,DEST,BUILD
    from cp22_data import dump
    from cp55_route import transfer
    g=truth()
    report={}
    for tag,label in [('two400','two'),('three53','three'),('two400','cp55_400'),('three53','cp55_53')]:
        p=read(BUILD/f'fold0/{tag}.json')
        if label.startswith('cp55'):
            p=transfer(p,read(DEST/f'cp37-{tag}.json'))
            tag='cp55-'+tag
        h=read(BUILD/f'cp69/{label}-0.65.json')
        y=read(BUILD/f'cp70-native/{tag}-e14-1.0-0.6.json')
        ref=evaluate(p,g)
        report[tag]={'base':ref}
        for mode in ['vote','avg','limited','three']:
            q={n:agree(p[n],h[n],y[n],mode) for n in p}
            m=evaluate(q,g)
            print(tag,mode,round(m['primary'],6),*[round(m[k]-ref[k],5) for k in ('primary','alternative','ap50','ap75','ap90')])
            report[tag][mode]=m
        dump(BUILD/'cp71/scores.json',report)


if __name__=='__main__':
    evaluate_all()
