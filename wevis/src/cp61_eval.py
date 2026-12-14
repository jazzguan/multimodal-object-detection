"""Evaluate calibrated side likelihoods with COCO AP and true one-to-one TP changes."""
from cp45_panels import np,read,truth,BUILD,WV,dump
from cp61_profiles import D,R,NORMAL,argparse,SPLIT
from cp57_edges import relocate
from cp45_panels import arr
from pool_metrics import small_ap75,map_on


def decision(rows,size,logits,scale=1.,temperature=1.):
    step=np.clip(np.tile(rows[:,3:5]*size,2)/67,.8,4.5)
    wh=np.tile(rows[:,3:5]*size,2);sigma=scale*np.clip((.025*wh+1.45)/step,1.1,4.2)
    grid=np.arange(-R,R+1,dtype=float);z=logits/temperature-.5*(grid/sigma[...,None])**2
    prob=np.exp(z-z.max(2,keepdims=True));prob/=prob.sum(2,keepdims=True)
    mu=prob@grid;sd=np.sqrt(np.maximum(0,prob@(grid**2)-mu**2))
    weight=np.clip(1.75-sd/sigma*.9,.15,1.);d=mu*weight*step*NORMAL/np.tile(size,2)
    return d,sd*step/wh


def update(p,d,ratio):
    out={};i=0
    for n in sorted(p):
        a=p[n];out[n]=relocate(a,d[i:i+len(a)],ratio);i+=len(a)
    assert i==len(d);return out


def run(a):
    g=truth();folder=D/a.name;config=read(folder/'run.json');assert config['split']==sha(SPLIT)
    meta=read(WV/'fold0/images.json');sizes={n:[v['width'],v['height']] for n,v in meta.items()};summary={}
    for tag in ('two400','three53'):
        p=read(BUILD/'fold0'/f'{tag}.json');src=np.load(D/f'{tag}.npz');rows=src['rows'];size=src['size'];ids=sorted(p)
        assert np.array_equal(rows,arr([b for n in ids for b in p[n]]))
        base=map_on(p,g,ids);result=summary[tag]={};ref=small_ap75(p,g,sizes);print(tag,'initial',base['map50_95'],ref,flush=True)
        for ep in a.epochs:
            logits=np.load(folder/f'e{ep}.npz')[tag];d,sd=decision(rows,size,logits)
            q=update(p,d,1.);m=map_on(q,g,ids);s=small_ap75(q,g,sizes);result[ep]=dict(metrics=m,small75=s)
            print(ep,'AP',round(m['map50_95'],6),'delta',np.round([m[k]-base[k] for k in ['map50_95','map50','map75']]+[s-ref],5),flush=True)
            dump(folder/f'{tag}-e{ep}.json',q)
    dump(folder/'eval.json',summary)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--name',default='line-v1');ap.add_argument('--epochs',nargs='+',type=int,default=[1,4,8,12,16]);run(ap.parse_args())
