"""Evaluate genuine incremental value against #47, CP55 and an intentionally strong control."""
from cp62_consensus import np,adapt,apply,iou
from cp45_panels import read,arr,truth,BUILD,WV,DEST,dump,strata
from cp22_data import sha,SPLIT
from cp55_route import transfer
from cp32_eval import as_boxes
from pool_metrics import map_on,small_ap75
from metrics import _match
from pathlib import Path
import time,argparse


def anchors(tag):
    p=read(BUILD/'fold0'/f'{tag}.json');route=transfer(p,read(DEST/f'cp37-{tag}.json'))
    return {'original':p,'cp55':route,'strong':read(DEST/f'strong-{tag}.json')}


def assess(p,g,sizes):
    hit=np.zeros(10,int);ids=sorted(p)
    for n in ids:
        z=arr(p[n]);t=g[n]
        for c in np.unique(t[:,0]):hit+=_match(z[z[:,0]==c],t[t[:,0]==c]).sum(0)
    m=map_on(p,g,ids);per=m['per_class']
    return dict(ap=m['map50_95'],ap50=m['map50'],ap75=m['map75'],small75=small_ap75(p,g,sizes),
        common=float(np.mean([v['ap'] for c,v in per.items() if c in (0,2,3,4,5,6,8,9)])),
        weighted=float(np.average([t['ap'] for t in per.values()],weights=[t['gt'] for t in per.values()])),
        hits=hit.tolist(),per=per)


def run(views,root,tag,probe=False):
    g=truth();meta=read(WV/'fold0/images.json');sizes={n:(v['width'],v['height']) for n,v in meta.items()}
    ids=set(views[0]);assert all(set(v)==ids for v in views) and ids<=set(g)
    assert len(ids)==(32 if probe else 400);sets=['two400'] if probe else ['two400','three53']
    out={'split':sha(SPLIT),'tag':tag,'views':len(views),'code':sha(Path(__file__).with_name('cp62_consensus.py')),'controls':{}}
    for panel in sets:
        for k,p in anchors(panel).items():
            p={n:p[n] for n in sorted(ids&set(p))};base=assess(p,g,sizes)
            changes={n:adapt(r,[v[n] for v in views]) for n,r in p.items()};series={'base':base}
            for key,loc,score in [('joint',True,True),('loc',True,False),('rank',False,True)]:
                q={n:apply(v,changes[n],loc,score) for n,v in p.items()}
                assert all(len(v)==len(q[n]) and np.isfinite(arr(q[n])).all() for n,v in p.items())
                val=assess(q,g,sizes);delta={i:val[i]-base[i] for i in ['ap','common','weighted','ap50','ap75','small75']}
                val.update(delta=delta,new_hits=(np.array(val['hits'])-base['hits']).tolist());series[key]=val
                if key=='joint':print(panel,k,round(val['ap'],6),np.round(list(delta.values()),5),np.array(val['new_hits'])[[0,5,8,9]],flush=True)
            out['controls'][panel+'-'+k]=series;dump(root/('cp62-'+tag+'.json'),out)
    return out


def main(a):
    root=BUILD/a.name;folder=root/'decode'/a.checkpoint
    def load(view,probe=False):
        prefix='probe-32-' if probe else '';data=read(folder/f'{prefix}val-{view}-mass.json')
        assert data['spec']['split']=='val' and data['spec']['view']==view and data['spec']['checkpoint']==sha(root/(a.checkpoint+'.pt'))
        return as_boxes(data['records'],True,.8)
    if a.control:return run([read(WV/'fold0/cp21b_merged_val400.json')],BUILD/'cp62','existing-view')
    if a.probe:return run([load('r',True)],folder,'probe',True)
    if a.wait:
        deadline=time.time()+4*3600
        while not (root/'decision.json').is_file():
            if time.time()>=deadline:raise RuntimeError('Validation results not available')
            time.sleep(25)
        doc=read(root/'decision.json');assert doc['model']==sha(root/(a.checkpoint+'.pt'))
        if doc['status'].startswith('stop'):return run([load('r',True)],folder,'probe',True)
    run([load('r')],folder,'r')
    if a.wait:
        while read(root/'decision.json')['status']=='multi-view validation':
            if time.time()>=deadline:raise RuntimeError('Additional views not available')
            time.sleep(25)
    if (folder/'val-combined-r-n-f.metrics.json').is_file():run([load(k) for k in ['r','n','f']],folder,'rnf')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',default='cp52-native-f0-v1');p.add_argument('--checkpoint',default='e3')
    for k in ('control','probe','wait'):p.add_argument('--'+k,action='store_true')
    main(p.parse_args())
