"""Compare the CP29 detector under fixed schedules and out-of-fold image groups."""
import argparse, json
from pathlib import Path
import numpy as np
from metrics import evaluate_map, _match
from cp22_data import BUILD,dump,labels,split


def load(p):return json.loads(Path(p).read_text())


def area_iou(a,b):
    d=np.abs(a[...,0:2]-b[...,0:2]);wh=a[...,2:4];other=b[...,2:4]
    inter=np.maximum(0,np.minimum(np.minimum(wh,other),(wh+other)*.5-d)).prod(-1)
    return inter/np.maximum(wh.prod(-1)+other.prod(-1)-inter,1e-10)


def pool(views,limit=12,cut=.065,thr=.44):
    if len(views)==1:return views[0][:limit]
    a=np.array([[*row[1:],j] for j,view in enumerate(views) for row in view[:limit] if row[5]>=cut]).reshape(-1,6)
    a=a[np.argsort(-a[:,4])];out=[]
    while len(a) and len(out)<limit:
        select=area_iou(a[0,:4],a[:,:4])>=thr
        members=a[select];members=members[np.unique(members[:,5],return_index=True)[1]]
        s=members[:,4];box=np.average(members[:,:4],axis=0,weights=s**1.35)
        score=.15*s.max()+.85*s.sum()/len(views)
        out.append([10,*box.tolist(),float(score)])
        a=a[~select]
    return sorted(out,key=lambda row:-row[-1])


def collect(tag,steps,scales=(1.5,2.,2.5,3.),folds=range(5)):
    meta=split()[0];p={}
    for fold in folds:
        views=[]
        for group in tag.split('+'):
            d=BUILD/f'cp29-{group}-f{fold}'/'views'
            use=[1600] if group=='rgb' and '+' in tag else steps
            views.extend(load(d/f'{s}-{z:g}-{f}.json') for s in use for z in scales for f in (0,1))
        for n in views[0]:
            assert n not in p and meta[n]['fold']==fold
            p[n]=pool([v[n] for v in views])
    return p


def stats(p,gt):
    keys=sorted(p);return evaluate_map([p[n] for n in keys],[gt[n] for n in keys])


def modify(rows,new,w=.3,bonus=.12,missing=.24):
    out=[list(r) for r in rows if r[0]!=10];old=[list(r) for r in rows if r[0]==10]
    base=np.array(old).reshape(-1,6); fresh=np.array(new).reshape(-1,6)
    left=set(range(len(fresh)))
    for r in old:
        match=area_iou(np.array(r[1:5]),fresh[:,1:5])
        eligible=[j for j in left if match[j]>=.38]
        if eligible:
            j=max(eligible,key=lambda k:match[k]*(fresh[k,5]+.1)**.35);left.remove(j)
            v=fresh[j,5];a=w*min(1,v/.40)
            r[1:5]=((1-a)*np.array(r[1:5])+a*fresh[j,1:5]).tolist()
            r[5]+=bonus*(1-r[5])*v
        out.append(r)
    if missing:
        for j in sorted(left):
            f=fresh[j]
            if f[5]>.1 and area_iou(f[1:5],base[:,1:5]).max(initial=0)<.35:
                out.append([10,*f[1:5].tolist(),float(missing*f[5])])
    return sorted(out,key=lambda r:-r[5])[:100]


def summarize(tag,steps):
    dest=BUILD/('cp29-compare-'+tag+'-'+'-'.join(map(str,steps)))
    pr=collect(tag,steps)
    gt={n:labels(n) for n in pr}
    assert len(pr)==149
    entry=stats(pr,gt)['per_class'][10]
    report=dict(oof=entry)
    print('all',entry,flush=True)
    dump(dest/'oof.json',pr)
    ref=load(BUILD/'cp24-rank'/'all-65-two400.json');assert len(ref)==400
    subset={n:p for n,p in pr.items() if n in ref}
    assert len(subset)==32
    gt={n:labels(n) for n in ref}
    print('subset',stats(subset,gt)['per_class'][10],flush=True)
    report['modes']={}
    for title,args in [('base',None),('new',{}),('onlybox',dict(bonus=0,missing=0)),('onlyadd',dict(bonus=0,w=0)),('onlyrank',dict(w=0,missing=0)),('softer',dict(w=.15,bonus=.06,missing=.12)),('strong',dict(w=.55,bonus=.3,missing=.45))]:
        results={n:modify(v,pr[n],**args) if args is not None and n in pr else v for n,v in ref.items()}
        s=stats(results,gt);m=s['per_class'][10]
        low=stats({n:results[n] for n in subset},gt)['per_class'][10]
        print(title,*(round(x,6) for x in [s['map50_95'],m['ap'],low['ap'],low['ap50'],low['ap75']]),*(round(low[t]*low['gt']) for t in ('recall50','recall75')),flush=True)
        report['modes'][title]=dict(main=s,low=low)
    dump(dest/'summary.json',report)


if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--tag',default='tri')
    cli.add_argument('--step',nargs='+',type=int,default=[1600]);a=cli.parse_args();summarize(a.tag,a.step)
