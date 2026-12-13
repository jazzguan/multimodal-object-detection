"""Factorial experiment: new family upstream, image support downstream."""
import argparse,json
from cp35_eval import FOLD,TM_PATH,context,measure,delta_metrics,read_predictions,clean_names,BUILD,SPLIT,dump,sha,record,fuse
from cp34_assess import load
from cp36_mix import prepare,mix
from cp24_interval import paired

CASES={
    'wbf':dict(move=0.,rank=0.),
    'location':dict(move=.65,rank=0.),
    'rank':dict(move=0.,rank=.5),
    'hybrid':dict(move=.60,rank=.45),
    'confidence':dict(move=.40,rank=.80),
    'new_down':dict(move=.60,rank=.45,add=.5),
    'location_high':dict(move=1.,rank=.45),
}


def controls(ctx):
    leg=read_predictions(FOLD/'vlm_cp21b_cp9_val400.json');tm=read_predictions(TM_PATH)
    det=read_predictions(FOLD/'cp18a_val400_xc.json');result={}
    for tag,names,old in [('three53',clean_names()[1],tm),('two400',sorted(ctx[0]),None)]:
        raw=read_predictions(BUILD/'fold0'/f'{tag}.json');ref,shifts=load(tag)
        result[tag]=(leg,old,det,names,raw,ref,shifts,measure(raw,ctx),measure(ref,ctx))
    return result


def variations(data,h2,settings,ctx):
    leg,old,det,names,raw,ref,shifts,original,base=data
    new=fuse(leg,old,det,h2,names,**settings)
    patch=prepare(raw,ref,shifts,new,h2,ctx[1])
    return new,patch


def assess(folder,keys,weights,methods,interval=False):
    ctx=context();sets=controls(ctx)
    cfg=json.loads((folder/'config.json').read_text());assert cfg['fold']==0 and cfg['split_sha']==sha(SPLIT)
    for key in keys:
        path=folder/(key+'.json');h=read_predictions(path);assert h.keys()==ctx[0].keys()
        for w in weights:
            settings=dict(weight=w,threshold=.7,power=1.45,cut=.07,cpw=.5)
            result=dict(src=sha(path),settings=settings,tests={})
            for tag,data in sets.items():
                p,patch=variations(data,h,settings,ctx);base=data[-1]
                for method in methods:
                    mix_cfg=CASES[method];pred=mix(p,patch,**mix_cfg)
                    m=measure(pred,ctx);d=delta_metrics(m,base);r=record(dict(metrics=m,delta=d),base)
                    r.update(mAP=m['map50_95'],noTri=d['noTri'],common9=d['common9'],vs47=m['map50_95']-data[-2]['map50_95'],folds=d['folds'])
                    if interval:r['paired']=paired(data[5],pred,ctx)
                    result['tests'].setdefault(method,dict(config=mix_cfg))[tag]=r
                    print(key,w,tag,method,*[round(r[k],5) for k in ['mAP','delta','no_uav','noTri','weighted','small75','positive']],flush=True)
                dump(folder/f'cp36-{key}-{w:g}.json',result)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('--keys',nargs='+',required=True)
    p.add_argument('--weights',nargs='+',type=float,default=[.85]);p.add_argument('--methods',nargs='+',default=list(CASES))
    p.add_argument('--interval',action='store_true');a=p.parse_args();assess(BUILD/a.name,a.keys,a.weights,a.methods,a.interval)
