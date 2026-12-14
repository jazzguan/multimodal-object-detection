"""Scene-cross-fitted real prediction error correction with a clean TM stress test."""
from cp57_edges import np,encode,robust_fit,relocate
from cp45_panels import read,truth,BUILD,H2,WV,DEST,dump,strata
from cp22_data import SPLIT,sha
from pool_metrics import map_on
from pathlib import Path
import argparse
D=BUILD/'cp57'

def features(tag,sources,g,meta):
    p=read(BUILD/'fold0'/f'{tag}.json');e=read(BUILD/'cp26-e18'/f'{tag}-scaled26-v1-ema18.offsets.json')['offsets']
    out={}
    for n,rows in sorted(p.items()):
        if not rows:continue
        out[n]=encode(rows,[s[n] for s in sources],e[n],[meta[n]['width'],meta[n]['height']],g[n] if tag=='two400' else None)
    return p,out


def apply(data,meta):
    out={k:{} for k in data};counts=[];tr=data['two400'][1]
    for fold in range(5):
        held={n for n in tr if meta[n]['inner_fold']==fold};scenes={meta[n]['scene_group'] for n in held}
        fit=[v for n,v in tr.items() if meta[n]['scene_group'] not in scenes];assert len(fit)+len(held)==len(tr)
        coef=robust_fit(*(np.concatenate(col) for col in list(zip(*fit))[:3]));counts.append(len(fit))
        for tag,(p,x) in data.items():
            for n in p:
                if meta[n]['inner_fold']!=fold:continue
                if n not in x:out[tag][n]=np.zeros((0,4));continue
                z,_,_,scale=x[n];out[tag][n]=(z@coef).reshape(-1,4)*scale
    return out,counts


def metrics(q,g,ids):
    m=map_on(q,g,sorted(ids));per=m['per_class'];common=[v['ap'] for k,v in per.items() if k in (0,2,3,4,5,6,8,9)]
    return dict(ap=m['map50_95'],ap50=m['map50'],ap75=m['map75'],common=np.mean(common),weighted=sum(r['ap']*r['gt'] for r in per.values())/sum(r['gt'] for r in per.values()),per={k:r['ap'] for k,r in per.items()})


def check(tag,p,delta,g,meta,key):
    groups={'all':sorted(p)}
    if len(p)==400:groups.update(strata(g));groups.update({str(f):[n for n in p if meta[n]['inner_fold']==f] for f in range(5)})
    summary={}
    for amount in [0.,1.,.6]:
        q={n:relocate(rows,delta[n],amount) for n,rows in p.items()} if amount else p
        assert all(len(p[n])==len(q[n]) for n in p)
        m={k:metrics(q,g,v) for k,v in groups.items()};summary[str(amount)]=m
        a=m['all'];base=summary['0.0']['all'];d=[a[k]-base[k] for k in ('ap','ap50','ap75','common','weighted')]
        print(key,tag,amount,round(a['ap'],6),np.round(d,6),np.round([v['ap']-summary['0.0'][k]['ap'] for k,v in m.items() if k!='all'],5),flush=True)
        if amount==1:dump(D/f'{key}-{tag}.json',q)
    return summary

def run(a):
    g=truth();meta=read(WV/'fold0/images.json');sources=[read(WV/'fold0'/n) for n in ['vlm_cp21b_cp9_val400.json','cp18a_val400_xc.json']]
    if a.h2:sources.append(read(H2/f'cp37-e{a.h2}-tiles.json'))
    if a.extra:sources.append(read(a.extra))
    assert all(set(s)==set(g) for s in sources)
    key='h'+str(a.h2)+(('-'+Path(a.extra).stem) if a.extra else '')
    data={tag:features(tag,sources,g,meta) for tag in ['two400','three53']};delta,counts=apply(data,meta)
    doc=dict(split=sha(SPLIT),method=sha(Path(__file__).with_name('cp57_edges.py')),fit=counts)
    for tag,(p,_) in data.items():doc[tag]=check(tag,p,delta[tag],g,meta,key)
    dump(D/f'{key}.json',doc)

if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--h2',type=int,default=19);cli.add_argument('--extra');run(cli.parse_args())
