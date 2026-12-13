"""Evaluate appearance and boundary evidence on the same immutable WeVis candidates."""
from pathlib import Path
import argparse
import json
import numpy as np
from cp22_data import BUILD, dump, sha
from cp22_eval import reference, context, measure, delta_metrics
from cp22_predict import read_predictions, raw_outputs, correct
from cp23_predict import verify_rows, adjust
from pool_metrics import bootstrap


def run(a):
    ctx=context()
    out=BUILD/a.name
    out.mkdir(parents=True,exist_ok=True)
    report={'verifier':sha(a.verifier),'refiner':sha(a.refiner),'groups':{}}
    for tag in ('two400','three53'):
        src=a.controls/(tag+'.json')
        p=read_predictions(src)
        base=reference(p,tag,ctx)
        key=sha(src)+report['verifier']+report['refiner']+sha(Path(__file__).with_name('cp23_predict.py'))+sha(Path(__file__).with_name('cp22_predict.py'))
        cache=out/(tag+'-evidence.json')
        obj=json.loads(cache.read_text()) if cache.exists() else {}
        if obj.get('key')!=key:
            obj=dict(key=key,verifier=verify_rows(p,a.verifier),refiner=raw_outputs(p,a.refiner))
            dump(cache,obj)
        record=report['groups'][tag]={'base':base,'sha256':sha(src),'compare':{}}
        for label,blend,classification,localization in [('sem',0,.25,0),('loc',0,0,1.),('edges',.5,0,0),('combined',.5,.25,0),('full',.5,.25,1.)]:
            pred=adjust(correct(p,obj['refiner'],blend=blend,adaptive=True),obj['verifier'],strength=classification,localization=localization)
            stats=measure(pred,ctx)
            delta=delta_metrics(stats,base)
            row=record['compare'][label]=dict(metrics=stats,delta=delta,params=dict(blend=blend,adaptive=True,strength=classification,localization=localization))
            print(tag,label,'mAP',stats['map50_95'],'delta',delta,flush=True)
            if a.interval==label:
                draws=lambda boxes:np.array(bootstrap(boxes,ctx[0],ctx[2],return_draws=True))
                row['ci95']=np.percentile(draws(pred)-draws(p),[2.5,97.5]).tolist()
            dump(out/'report.json',report)
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--name',default='cp23-fold0')
    p.add_argument('--controls',type=Path,default=BUILD/'fold0')
    p.add_argument('--refiner',type=Path,default=BUILD/'boundary-precision-v2/ema12.pt')
    p.add_argument('--verifier',type=Path,default=BUILD/'verify-dino-v1/head16.pt')
    p.add_argument('--interval')
    run(p.parse_args())
