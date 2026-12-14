"""Paired scene bootstrap for CP67, model-vs-control and deployment proxy-vs-CP55."""
import argparse
import numpy as np
from cp67_audit import RUN,read,truth,BUILD,DEST,dump,transfer,split
from pool_metrics import bootstrap,map_on


def compare(p,q,gt,meta,reps):
    assert set(p)==set(q)
    ids=sorted(p);groups={n:meta[n]['scene_group'] for n in ids}
    score=lambda a:map_on(a,gt,ids)['map50_95']
    sample=lambda a:np.array(bootstrap(a,gt,groups,repetitions=reps,return_draws=True))
    delta=sample(p)-sample(q)
    return dict(images=len(ids),scenes=len(set(groups.values())),delta=score(p)-score(q),interval=np.percentile(delta,[2.5,97.5]).tolist())


def run(e,reps):
    gt=truth();meta,_,va=split();assert set(va)==set(gt)
    bank={k:read(RUN/f'{k}-e{e}.json') for k in ['tri','rgb']}
    out={'epoch':e,'repetitions':reps}
    out['tri-rgb']=compare(bank['tri'],bank['rgb'],gt,meta,reps);print('tri-rgb',out['tri-rgb'],flush=True)
    for tag in ['two400','three53']:
        base=transfer(read(BUILD/'fold0'/f'{tag}.json'),read(DEST/f'cp37-{tag}.json'))
        control,full=[read(RUN/f'location-{e}-{tag}-{key}.json') for key in ('control','all')]
        out[tag]={}
        for key,p in [('cp55',base),('control',control)]:
            out[tag][key]=compare(full,p,gt,meta,reps);print(tag,'all vs',key,out[tag][key],flush=True)
    dump(RUN/f'bootstrap{e}.json',out)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--epoch',type=int,required=True);p.add_argument('--reps',type=int,default=500)
    a=p.parse_args();run(a.epoch,a.reps)
