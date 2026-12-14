"""Use teacher-forced multimodal coordinate posteriors with cross-view consistency."""
import json,argparse,numpy as np
from cp25_geometry import corners,center


def outputs(rows,views,*,move=.55,rescore=0.,agree=False):
    b=np.array(rows,float).reshape(-1,6)
    if not len(b):return []
    a=np.full((len(views),len(b),4,4),0.,float)
    for j,v in enumerate(views):
        if not v:continue
        q=np.array(v);indices=q[:,0].astype(int);assert len(set(indices))==len(indices)
        a[j,indices]=q[:,1:].reshape(-1,4,4)
    mu,sig,mass,conf=a.transpose(2,0,1,3)
    wh=np.tile(b[:,3:5],2);xy=corners(b[:,1:5]);rounded=np.rint(xy*1000.)
    lo=rounded[:,:2].clip(0,999);hi=np.clip(rounded[:,2:],lo+1,1000)
    width=np.tile(hi-lo,2);resid=np.c_[lo,hi]/1000.-xy
    offset=mu*width/1000.+resid
    trust=np.sqrt(np.minimum(1.,mass/.66))*np.minimum(1.,.07/(.005+sig))
    change=(offset*trust).mean(0)
    if agree and len(views)>1:change*=np.abs((np.sign(offset)*np.minimum(1.,mass/.1)).mean(0))
    if move:
        delta=move*change.clip(-.15*wh,.15*wh)
        upd=(xy+delta).clip(0.,1.);valid=(upd[:,2:]>upd[:,:2]).all(1)&(trust.sum((0,2))>0)
        b[valid,1:5]=center(upd[valid])
    if rescore:
        # First position is ambiguous in crowded scenes. Retain probabilities
        # of the following three coordinates as independent support for the box.
        q=np.power(np.clip(mass[:,:,1:],0,1),.5).mean(2)
        sharp=np.exp(-(sig[:,:,1:]+np.abs(mu[:,:,1:])*.5).mean(2)*6)
        score=(q*sharp).mean(0);active=mass.sum((0,2))>0
        b[active,5]*=np.exp(rescore*(score[active]-.50));b[:,5]=b[:,5].clip(1.e-6,1.)
    return sorted(b.tolist(),key=lambda r:-r[5])


def evaluate(a):
    from cp22_data import BUILD,dump,sha,ROOT
    from fuse_teammate import read_gt
    from pool_metrics import map_on
    folder=BUILD/a.name/'probe'/a.checkpoint
    for tag in a.tags:
        src=BUILD/'cp24-rank'/('all-65-'+tag+'.json');prior=json.loads(src.read_text());views=[]
        for view in a.views:
            doc=json.loads((folder/f'{tag}-{view}.json').read_text());assert doc['info']['source']==sha(src)
            views.append(doc['rows'])
        keys=sorted(set.intersection(set(prior),*map(set,views)))
        if not a.partial:assert len(keys)==len(prior)
        gt={n:read_gt(ROOT/'data/Train2000/labels'/(n+'.txt')).astype('f').astype(float) for n in keys}
        m=map_on(prior,gt,keys);out=dict(prior=m)
        for name,params in [('shift',{}),('agree',dict(agree=True)),('quality',dict(move=0.,rescore=1.)),('both',dict(rescore=1.,agree=True))]:
            p={n:outputs(prior[n],[v[n] for v in views],**params) for n in keys};r=map_on(p,gt,keys);out[name]=r
            print(tag,len(keys),name,round(r['map50_95'],5),*[round(r[k]-m[k],5) for k in ['map50_95','map50','map75']],flush=True)
        if not a.partial:dump(folder/('eval-'+tag+'-'+'-'.join(a.views)+'.json'),out)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',default='cp32-ground-v1');p.add_argument('--checkpoint',required=True)
    p.add_argument('--views',nargs='+',default=['n','f']);p.add_argument('--tags',nargs='+',default=['two400','three53']);p.add_argument('--partial',action='store_true')
    evaluate(p.parse_args())
