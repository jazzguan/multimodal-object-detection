"""Scene cross-fitted quality estimation for CP30 corroboration and new boxes."""
import argparse,json
from cp24_rank import context,collect,crossfit,measure,delta_metrics,read_predictions,dump,BUILD,sha,FOLD,fit
from cp22_data import SPLIT
from cp25_joint import transfer
from cp33_evidence import evidence,post
from metrics import _match
from threadpoolctl import threadpool_limits
import numpy as np


def novel_labels(base,candidates,gt):
    all_targets=[]
    for n in sorted(base):
        if not candidates[n]:continue
        p=np.asarray(base[n]+candidates[n]);target=np.zeros(len(p));g=gt[n]
        for c in np.unique(p[:,0]):
            take=p[:,0]==c
            target[take]=_match(p[take],g[g[:,0]==c]).mean(1)
        all_targets.extend(target[len(base[n]):])
    return np.asarray(all_targets)


def build(tag,ctx,h2,leg,det):
    base=read_predictions(BUILD/'fold0'/(tag+'.json'))
    ref=read_predictions(BUILD/'cp24-rank'/('all-65-'+tag+'.json'))
    ranked=transfer(base,ref)
    s=np.array([r[5] for n in sorted(base) for r in ranked[n]])
    gt=ctx[0] if tag=='two400' else None
    vis=json.loads((BUILD/'cp23-fold0'/(tag+'-evidence.json')).read_text())
    data=collect(base,ctx[1],leg,det,vis,gt)
    ev=evidence(base,h2,ctx[1],leg,det)
    assert np.array_equal(data['names'],ev['names'])
    x=np.column_stack([data['X'],ev['features']]);data['X']=x
    novel=dict(names=ev['novel_names'],X=ev['novel_x'],first=0,middle=0)
    if gt is not None:novel['y']=novel_labels(base,ev['extra'],gt)
    return dict(base=base,ref=ref,s=s,data=data,novel=novel,ev=ev)


def verify(a):
    ctx=context();folder=BUILD/a.name;dest=folder/('cp33-'+a.key);dest.mkdir(exist_ok=True)
    assert json.loads((folder/'config.json').read_text())['fold']==0
    assert json.loads((folder/'config.json').read_text())['split_sha']==sha(SPLIT)
    source=folder/(a.key+'.json');h2=read_predictions(source);assert set(h2)==set(ctx[0])
    leg=read_predictions(FOLD/'vlm_cp21b_cp9_val400.json')
    det=read_predictions(FOLD/'cp18a_val400_xc.json')
    tags=['two400','three53']
    inputs=[build(tag,ctx,h2,leg,det) for tag in tags]
    with threadpool_limits(limits=2):
        results=crossfit(*[t['data'] for t in inputs],'all',ctx)
        extra=crossfit(*[t['novel'] for t in inputs],'all',ctx)
    train=inputs[0]['novel']
    print('potential new',len(train['y']),'positive',int((train['y']>0).sum()),'mean',float(train['y'].mean()),flush=True)
    report={'h2_sha':sha(source),'tests':{}}
    for i,(tag,ds) in enumerate(zip(tags,inputs)):
        b=measure(ds['ref'],ctx);report[tag]=b
        for description,amount,move,gain in [('new',0,0,.65),('score',.55,0,0),('rank',.55,0,.65),('move',.55,.18,.65),
                                              ('gentle',.3,.1,.45),('strong',.80,.30,.8)]:
            out=post(ds['base'],ds['s'],ds['ev'],results[i],extra[i],amount,move,gain)
            m=measure(out,ctx);d=delta_metrics(m,b)
            report['tests'].setdefault(description,{})[tag]=dict(metrics=m,delta=d,amount=amount,move=move,gain=gain)
            print(a.key,tag,description,round(m['map50_95'],6),*(round(d[k],5) for k in ['map50_95','map75','small_ap75','noTri']),
                  [round(x,4) for x in d['folds']],flush=True)
            dump(dest/f'{description}-{tag}.json',out)
        dump(dest/'report.json',report)


if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--name',required=True);cli.add_argument('--key',required=True)
    verify(cli.parse_args())
