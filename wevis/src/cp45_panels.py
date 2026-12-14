"""Evaluate precision on strong controls and a second, IoU-first assignment rule.
All code paths here use only Train2000. Never select a recipe from test outputs.
"""
import json
from pathlib import Path
import numpy as np
from cp22_data import BUILD, WV, CACHE, dump
from cp30_fusion import iou
from metrics import _match, _average_precision
from cp25_geometry import corners

H2=BUILD/'cp30-h2l-w1152-tri-f0-v3'
DEST=BUILD/'cp45'
LEVELS=np.arange(50,100,5)/100


def read(path):return json.loads(Path(path).read_text(encoding='utf8'))
def arr(rows):return np.asarray(rows,float).reshape(-1,6)


def truth():
    meta=read(CACHE/'holdout.json')['images']
    assert set(meta)==set(read(WV/'fold0/images.json')) and len(meta)==400
    return {n:np.asarray(r['labels'],float).reshape(-1,5) for n,r in meta.items()}


def panels(tag):
    raw=read(BUILD/'fold0'/f'{tag}.json'); assert tag in ('two400','three53')
    from cp36_eval import controls,context,variations,mix
    ctx=context(); ds=controls(ctx)[tag]
    def alt(epoch):
        h=read(H2/f'cp37-e{epoch}-tiles.json')
        new,patch=variations(ds,h,dict(weight=.85,threshold=.7,power=1.45,cut=.07,cpw=.5),ctx)
        return mix(new,patch,move=.65,rank=0.)
    from cp25_joint import transfer, evidence, correct
    ranked=read(BUILD/'cp24-rank'/f'all-65-{tag}.json')
    cp25=correct(transfer(raw,ranked),evidence(12,tag),blend=.5,quality=1.)
    return dict(old=raw,cp24=read(BUILD/'cp24-rank'/f'all-65-{tag}.json'),
                cp25=cp25,cp37=alt(10),
                cp44=read(BUILD/'cp44'/f'{tag}-pred.json'),strong=alt(19))


def align_iou(a,g):
    # Prefer maximal IoU first, as in detector validation suites. Predictions
    # are sorted by score and of the same class. One box per object and IoU.
    m=iou(a,g); hit=np.zeros((len(a),10),bool)
    if not len(a) or not len(g):return hit
    k=m.argmax(1);v=m.max(1)
    for j in np.unique(k[v>=.5]):
        i=np.argmax(m[:,j]*(k==j));hit[i]=v[i]>=LEVELS
    return hit


def evaluate(p,gt,keep=None):
    by=[[] for _ in range(12)];count=np.zeros(12,int)
    ids=sorted(p if keep is None else keep)
    for n in ids:
        a=arr(sorted(p[n],key=lambda b:-b[-1])[:100]);g=gt[n];count+=np.bincount(g[:,0].astype(int),minlength=12)
        for c in np.unique(a[:,0]).astype(int):
            r=a[a[:,0]==c];t=g[g[:,0]==c]
            by[c].append(np.column_stack((r[:,5],_match(r,t),align_iou(r,t))))
    scores=[];details={}
    for c in np.flatnonzero(count):
        x=np.vstack(by[c]) if by[c] else np.empty((0,21));x=x[np.argsort(-x[:,0],kind='stable')]
        ap=np.stack([_average_precision(x[:,j:j+10],count[c]) for j in (1,11)]) if len(x) else np.zeros((2,10))
        scores.append(ap);details[int(c)]=dict(gt=int(count[c]),ap=ap.mean(1).tolist(),by_iou=ap.tolist(),hits=x[:,1:11].sum(0).tolist())
    aps=np.mean(scores,0);return dict(primary=aps[0].mean(),alternative=aps[1].mean(),ap50=aps[0,0],ap75=aps[0,5],ap90=aps[0,8],per_class=details)


def strata(gt):
    nbr=read(BUILD/'cp41/neighbors.json')['ids'];uu=sorted(gt,key=lambda n:nbr[n][0][1]);assert len(uu)==400
    return {'all':uu,'far':uu[:200],'near':uu[200:]}


def main():
    gt=truth();report={}
    for tag in ['two400','three53']:
        bank=panels(tag);sets=strata(gt) if tag=='two400' else {'all':sorted(bank['old'])}
        for k,p in bank.items():
            vals={z:evaluate(p,gt,names) for z,names in sets.items()};m=vals['all']
            print(tag,k,*[round(m[l],6) for l in ['primary','alternative','ap50','ap75','ap90']],*[round(vals[z]['primary'],5) for z in sets if z!='all'],flush=True)
            report.setdefault(tag,{})[k]=vals
            if k=='cp25':assert abs(m['primary']-(.574108 if tag=='two400' else .589015))<.000002
            if k=='old':assert abs(m['primary']-(.564221 if tag=='two400' else .586183))<.000002
            dump(DEST/'panels.json',report)
        for k,p in bank.items():
            if k in ('strong','cp37','cp25'):dump(DEST/f'{k}-{tag}.json',p)

if __name__=='__main__':main()
