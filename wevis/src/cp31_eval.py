"""Estimate segmentation value on genuinely held-out scenes; do not use test labels."""
from __future__ import annotations
import json, argparse
import numpy as np
from cp22_eval import context,measure,delta_metrics
from cp22_data import dump,sha,BUILD
from cp22_predict import read_predictions
from cp24_rank import overlap
from cp31_geometry import modify,corners
from metrics import _match


def assess_mask(p,masks,gt):
    # Diagnostic only, labels do not enter mask extraction or transform.
    stats=[]
    for n,rows in p.items():
        if not rows:continue
        a=np.asarray(rows);g=gt[n];iou=overlap(a,g)*(a[:,0,None]==g[None,:,0])
        for i,item in enumerate(masks[n]):
            if item is None or not iou.shape[1] or iou[i].max()<.5:continue
            b=a[i];ref=g[iou[i].argmax()]
            target=(corners(ref[None,1:5])-corners(b[None,1:5]))[0]/np.tile(b[3:5],2)
            stats.append([b[0],item[0],item[1],item[4],*target,*item[5:9]])
    if not stats:return {}
    a=np.array(stats);a=a[(a[:,1]>.60)&(a[:,2]>.5)&(a[:,3]>.15)];result={}
    for c in [-1,*range(12)]:
        group=a if c<0 else a[a[:,0]==c]
        if len(group)<4:continue
        tg=group[:,4:8]*[1,1,-1,-1];sam=group[:,8:12]*[1,1,-1,-1]
        result[c]=dict(rows=len(tg),median_inset=np.median(sam-tg,0).tolist(),mean_abs_current=float(abs(tg).mean()),
                       mean_abs_mask=float(abs(tg-sam).mean()),correlation=float(np.corrcoef(tg.ravel(),sam.ravel())[0,1]))
    return result


def eval_one(folder,tag):
    ctx=context();p0=BUILD/'cp24-rank'/f'all-65-{tag}.json'
    p=read_predictions(p0);masks=json.loads((folder/f'{tag}.json').read_text());meta=json.loads((folder/f'{tag}.meta.json').read_text())
    assert meta['input_sha']==sha(p0)
    assert all(f is not None or r[5]<meta['cut'] for n in p for r,f in zip(p[n],masks[n],strict=True))
    base=measure(p,ctx);report={'diagnostic':assess_mask(p,masks,ctx[0]),'base':base,'tests':{}}
    print(tag,'baseline',base['map50_95'],report['diagnostic'].get(-1),flush=True)
    for key,args in [('edge',dict(pad=0)),('weak',dict(amount=.15)),('pad',dict()),('half',dict(amount=.50)),
                     ('pad4',dict(pad=.04)),('robust',dict(variant=1,pad=.04)),('strict',dict(variant=2,pad=.04)),
                     ('loose',dict(variant=3,pad=.01)),('quality',dict(amount=0.,quality=.3)),('both',dict(quality=.3))]:
        q=modify(p,masks,**args);measurement=measure(q,ctx);delta=delta_metrics(measurement,base)
        report['tests'][key]=dict(config=args,metrics=measurement,delta=delta)
        print(key,*[round(measurement[k],6) for k in ['map50_95','map75','small_ap75']],
              'delta',round(delta['map50_95'],6),[round(x,4) for x in delta['folds']],flush=True)
    dump(folder/(tag+'-report.json'),report)

if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--name',default='cp31-sam4x4');cli.add_argument('--tag',nargs='+',default=['two400','three53'])
    a=cli.parse_args()
    for tag in a.tag:eval_one(BUILD/a.name,tag)
