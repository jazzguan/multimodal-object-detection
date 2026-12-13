"""Evaluate controlled calibrations of the CP25 and CP26 offsets, no test data."""
from cp25_joint import evidence,transfer,read_predictions,BUILD,context,reference,measure,delta_metrics,dump,RANK,load_json
from cp25_geometry import adjust,average
import numpy as np
import argparse


def offsets(key,tag):
    if key.startswith('s'):
        ep=int(key[1:])
        return load_json(BUILD/f'cp26-e{ep}'/f'{tag}-scaled26-v1-ema{ep:02d}.offsets.json')['offsets']
    return evidence(int(key),tag)


def inputs(ctx,tag):
    p=read_predictions(BUILD/'fold0'/(tag+'.json'))
    r=read_predictions(RANK/('all-65-'+tag+'.json'))
    b=reference(p,tag,ctx)
    return p,transfer(p,r),b


def assess(keys,slug):
    ctx=context();out=BUILD/slug;out.mkdir(exist_ok=True)
    report={}
    for tag in ['two400','three53']:
        p,r,b=inputs(ctx,tag)
        for variant in keys:
            d=average([offsets(k,tag) for k in variant.split('+')])
            for mode,gain,qual,risk in [('flat',.5,1,False),('area',1,1,False),('axis',1,1,False),('area',.85,0,False),('area',1,1,True),('axis',1,1,True),('flat',.85,1,True)]:
                cfg=dict(mode=mode,amount=gain,quality=qual,risk=risk)
                prefix=variant+'-'+mode+'-'+str(gain)+'-'+str(qual)+'-'+str(int(risk))
                pred=adjust(r,ctx[1],d,**cfg)
                m=measure(pred,ctx);delta=delta_metrics(m,b)
                if prefix=='12-flat-0.5-1-0':
                    ref=load_json(BUILD/'cp25-e12/joint.json')[tag]['half_q']['metrics']
                    assert abs(m['map50_95']-ref['map50_95'])<1e-10
                result=report.setdefault(prefix,dict(models=variant.split('+'),settings=cfg))
                result[tag]=dict(metrics=m,delta=delta)
                print(tag,prefix,'%.6f'%m['map50_95'],*(f'{delta[t]:+.5f}' for t in ['map50_95','map75','small_ap75','noTri','gt_weighted']),np.round(delta['folds'],4),flush=True)
                dump(out/'report.json',report)
    print('DONE')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--models',nargs='+',default=['12','12+16','8+12+16+24']);ap.add_argument('--name',default='cp25-scales');a=ap.parse_args();assess(a.models,a.name)
