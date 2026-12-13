"""CP35: validate CP21b + TM + CP18a + H2 fusion before score revisions."""
import argparse,json
from cp22_eval import FOLD,TM_PATH,context,measure,delta_metrics,read_predictions,reference,clean_names
from cp22_data import BUILD,SPLIT,dump,sha
from cp30_check import record
from cp35_cross import fuse

SEEDS={
    'H2only':dict(cpw=0.,weight=.50),
    'add25':dict(weight=.25),
    'add50':dict(weight=.5),
    'add85':dict(weight=.85),
    'light':dict(weight=.40,power=1.8,cut=.12),
    'wide':dict(weight=.50,threshold=.63),
}


def evaluate(folder,keys):
    ctx=context()
    cfg=json.loads((folder/'config.json').read_text());assert cfg['fold']==0 and cfg['split_sha']==sha(SPLIT)
    l=read_predictions(FOLD/'vlm_cp21b_cp9_val400.json');tm=read_predictions(TM_PATH)
    det=read_predictions(FOLD/'cp18a_val400_xc.json')
    datasets={}
    for tag,ids,old in [('three53',clean_names()[1],tm),('two400',sorted(ctx[0]),None)]:
        baseline=fuse(l,old,det,None,ids,weight=0.)
        m=reference(baseline,tag,ctx);ranked=measure(read_predictions(BUILD/'cp24-rank'/f'all-65-{tag}.json'),ctx)
        datasets[tag]=(ids,old,m,ranked)
    for key in keys:
        path=folder/(key+'.json');extra=read_predictions(path);assert extra.keys()==ctx[0].keys()
        report=dict(src=sha(path),tests={})
        for tag,(ids,old,m,ranked) in datasets.items():
            for label,recipe in SEEDS.items():
                p=fuse(l,old,det,extra,ids,**recipe);z=measure(p,ctx);delta=delta_metrics(z,m)
                rec=record(dict(metrics=z,delta=delta),m)
                rec.update(mAP=z['map50_95'],noTri=delta['noTri'],common9=delta['common9'],vsCP24=z['map50_95']-ranked['map50_95'],folds=delta['folds'])
                report['tests'].setdefault(label,dict(params=recipe))[tag]=rec
                print(key,tag,label,*[round(rec[k],5) for k in ['mAP','delta','vsCP24','no_uav','noTri','weighted','small75','positive']],flush=True)
            dump(folder/f'cp35-{key}.json',report)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('--keys',required=True,nargs='+')
    a=p.parse_args();evaluate(BUILD/a.name,a.keys)
