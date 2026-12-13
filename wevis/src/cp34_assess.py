"""Evaluate the contribution of H2 to the actual CP24 ensemble, by scene."""
from __future__ import annotations
from collections import defaultdict,deque
import argparse,json
import numpy as np
from cp22_data import BUILD,sha,dump,SPLIT
from cp22_predict import read_predictions
from cp22_eval import context,measure,delta_metrics
from cp25_scale_eval import offsets
from cp30_check import record
from cp34_vote import votes,adjust

SCHEMES={
    'plain':dict(mode='plain',move=.23),
    'small':dict(mode='small',move=.38),
    'concur':dict(mode='concur',move=.55),
    'concur_high':dict(mode='concur',move=.8),
    'both':dict(mode='both',move=.42),
    'protect':dict(mode='both',move=.5,protect=.8),
    'rerank':dict(mode='plain',move=0.,rerank=.34),
    'mixed':dict(mode='both',move=.42,rerank=.34),
    'fine':dict(mode='both',move=.36,edge=.40,rerank=.24,verify=.40),
}


def align(prior,raw,shifts,*,digits=None):
    def key(r):return tuple(round(float(v),digits) for v in r[:5]) if digits else tuple(r[:5])
    result={}
    for n,rows in prior.items():
        lookup=defaultdict(deque)
        for b,d in zip(raw[n],shifts[n],strict=True):lookup[key(b)].append(d)
        result[n]=[lookup[key(r)].popleft() for r in rows]
        assert not any(lookup.values())
    return result


def load(tag):
    prior=read_predictions(BUILD/'cp24-rank'/f'all-65-{tag}.json')
    raw=read_predictions(BUILD/'fold0'/f'{tag}.json')
    return prior,align(prior,raw,offsets('s18',tag))


def evaluate(folder,keys,schemes=SCHEMES):
    cfg=json.loads((folder/'config.json').read_text());assert cfg['fold']==0 and cfg['split_sha']==sha(SPLIT)
    ctx=context()
    controls={}
    for tag in ['three53','two400']:
        prior,shift=load(tag);controls[tag]=(prior,shift,measure(prior,ctx))
    for key in keys:
        src=folder/(key+'.json');h=read_predictions(src);assert sorted(h)==sorted(ctx[0])
        out=folder/('assess-'+key);report=dict(source=sha(src),tests={})
        for tag,(ref,shift,base) in controls.items():
            ev=votes(ref,h,shift);report[tag]=base
            for mode,kws in schemes.items():
                p=adjust(ref,ev,ctx[1],**kws);m=measure(p,ctx);d=delta_metrics(m,base)
                row=record(dict(metrics=m,delta=d),base)
                row.update(noTri=d['noTri'],common9=d['common9'],folds=d['folds'],map=m['map50_95'])
                report['tests'].setdefault(mode,dict(cfg=kws))[tag]=row
                print(key,tag,mode,*[round(row[t],5) for t in ['map','delta','no_uav','noTri','weighted','ap75','small75','positive']],flush=True)
            dump(out/'report.json',report)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('--keys',nargs='+',required=True)
    a=p.parse_args();evaluate(BUILD/a.name,a.keys)
