"""Evaluate transfer of CP24's original ranking to CP36 detector fusion."""
import argparse,json
from cp36_eval import (BUILD,context,controls,read_predictions,variations,measure,delta_metrics,record,sha,dump,paired)
from cp38_balance import balance

OPTIONS={
    'fresh':dict(amount=0.),
    'linear':dict(amount=.35),
    'equal':dict(amount=.55),
    'anchor':dict(amount=.78),
    'keep':dict(amount=.90,singles=.45),
    'guard':dict(amount=.55,guard=True),
    'power':dict(amount=.38,mode='power'),
    'protect':dict(amount=.50,mode='protected',singles=.72),
}


def check(folder,keys,weight,methods,ci=False):
    ctx=context();sets=controls(ctx)
    for key in keys:
        src=folder/(key+'.json');extra=read_predictions(src);assert set(extra)==set(ctx[0])
        spec=dict(weight=weight,threshold=.70,power=1.45,cut=.07,cpw=.5)
        report=dict(sha=sha(src),settings=spec,tests={})
        for tag,data in sets.items():
            p,patch=variations(data,extra,spec,ctx);base=data[-1]
            for name in methods:
                kw=dict(move=.65,**OPTIONS[name]);pred=balance(p,patch,**kw)
                m=measure(pred,ctx);d=delta_metrics(m,base);r=record(dict(metrics=m,delta=d),base)
                r.update(mAP=m['map50_95'],noTri=d['noTri'],common9=d['common9'],vs47=m['map50_95']-data[-2]['map50_95'],folds=d['folds'])
                if ci:r['paired']=paired(data[5],pred,ctx)
                report['tests'].setdefault(name,dict(config=kw))[tag]=r
                print(key,tag,name,*[round(r[k],5) for k in ['mAP','delta','no_uav','noTri','weighted','small75','positive']],flush=True)
            dump(folder/f'cp38-{key}-{weight:g}.json',report)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('--keys',nargs='+',required=True)
    p.add_argument('--methods',nargs='+',default=list(OPTIONS));p.add_argument('--weight',type=float,default=.85);p.add_argument('--ci',action='store_true')
    a=p.parse_args();check(BUILD/a.name,a.keys,a.weight,a.methods,a.ci)
