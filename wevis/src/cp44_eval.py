"""Apply scene specialists to held-out #47 and check per-scene and per-class transfer."""
import json,numpy as np
from cp22_data import BUILD,dump,ROOT,WV
from cp44_specialists import combine,lookup
from fuse_teammate import read_gt
from pool_metrics import map_on,bootstrap
D=BUILD/'cp44';read=lambda p:json.loads(p.read_text())


def cases(tag,options=None):
    prior=read(BUILD/'fold0'/(tag+'.json'));scene=read(BUILD/'cp43/pred.json');uav=read(BUILD/'cp40/local-v1'/(tag+'.json'))
    if options is None:options={}
    return prior,{n:combine(p,scene[n],lookup(p,uav.get(n)),**options) for n,p in prior.items()}


def compare(p,q,tag,ci=False):
    ids=sorted(p);assert sorted(q)==ids
    meta=read(WV/'fold0/images.json');gt={n:read_gt(ROOT/'data/Train2000/labels'/(n+'.txt')).astype('f').astype(float) for n in ids}
    scenes={n:meta[n]['scene_group'] for n in ids};folds=[[n for n in ids if meta[n]['inner_fold']==f] for f in range(5)]
    a=map_on(p,gt,ids);b=map_on(q,gt,ids);delta={k:b[k]-a[k] for k in ['map50_95','map50','map75']}
    cls={k:q['ap']-a['per_class'][k]['ap'] for k,q in b['per_class'].items()}
    delta['weight']=np.average(list(cls.values()),weights=[a['per_class'][k]['gt'] for k in cls])
    diff=[map_on(q,gt,n)['map50_95']-map_on(p,gt,n)['map50_95'] for n in folds]
    print(tag,'mAP',round(a['map50_95'],6),round(b['map50_95'],6),'delta',np.round(list(delta.values()),5),'folds',np.round(diff,5),'class',[(c,round(d,5)) for c,d in cls.items() if abs(d)>1.e-6],flush=True)
    out=dict(old=a,new=b,delta=delta,folds=diff,classes=cls)
    if ci:
        draws=lambda x:np.array(bootstrap(x,gt,scenes,return_draws=True))
        d=draws(q)-draws(p);out['interval']=np.percentile(d,[2.5,97.5]).tolist();out['positive']=float((d>0).mean())
        print('paired',out['interval'],out['positive'],flush=True)
    return out

if __name__=='__main__':
    import sys
    for t in ['two400','three53']:
        p,q=cases(t);out=compare(p,q,t,'--ci' in sys.argv)
        dump(D/(t+'.json'),out);dump(D/(t+'-pred.json'),q)
