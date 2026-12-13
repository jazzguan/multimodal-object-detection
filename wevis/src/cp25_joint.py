"""Hold CP24 scores fixed by original row identity while correcting the coordinates."""
from cp24_rank import *
from cp22_predict import correct
from cp24_interval import paired
from package_cp24 import load_train, RANK, load_json
from threadpoolctl import threadpool_limits
import argparse


def evidence(epoch,tag):
    return load_json(BUILD/f'cp25-e{epoch}'/f'{tag}-dino-edge-v1-ema{epoch:02d}.offsets.json')['offsets']


def transfer(p,ranked):
    from collections import defaultdict,deque
    aligned={}
    for n,rows in p.items():
        d=defaultdict(deque)
        for r in ranked[n]:d[tuple(r[:5])].append(r[5])
        aligned[n]=[[*r[:5],d[tuple(r[:5])].popleft()] for r in rows]
        if any(d.values()):raise ValueError(n)
    return aligned


def run(epoch):
    ctx=context();report={}
    for tag in ['two400','three53']:
        p=read_predictions(BUILD/'fold0'/(tag+'.json'));base=reference(p,tag,ctx)
        rank=read_predictions(RANK/('all-65-'+tag+'.json'));control=measure(rank,ctx)
        original_order=transfer(p,rank);offsets=evidence(epoch,tag)
        checks={}
        for mode,params in [('half',dict(blend=.5)),('adaptive',dict(blend=.5,adaptive=True)),('half_q',dict(blend=.5,quality=1.))]:
            q=correct(original_order,offsets,**params)
            stat=measure(q,ctx);delta=delta_metrics(stat,base);additional=delta_metrics(stat,control)
            print(tag,mode,'mAP %.6f'%stat['map50_95'],'vs 47 %+.5f'%delta['map50_95'],'vs CP24 %+.5f'%additional['map50_95'],
                  'AP75 %+.5f'%delta['map75'],'small %+.5f'%delta['small_ap75'],'groups',np.round(delta['folds'],4),flush=True)
            row=checks[mode]=dict(metrics=stat,vs47=delta,vs24=additional,params=params)
            if mode=='half':
                row['interval47']=paired(p,q,ctx);row['interval24']=paired(rank,q,ctx)
                dump(BUILD/f'cp25-e{epoch}'/('joint-'+tag+'.json'),q)
        report[tag]=checks;dump(BUILD/f'cp25-e{epoch}'/'joint.json',report)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--epoch',type=int,default=12)
    run(parser.parse_args().epoch)
