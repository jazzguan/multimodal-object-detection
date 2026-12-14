"""Measure a conservative route and audit its selection stability on held-out scenes."""
from cp55_route import ROUTE,transfer,np
from cp45_panels import BUILD,WV,DEST,read,truth,evaluate,strata,dump
from pool_metrics import map_on,bootstrap
from cp22_data import sha,SPLIT
from pathlib import Path
D=BUILD/'cp55'


def choose(plans,g):
    good=set(range(12));score=good.copy()
    for i,(old,move,rank) in enumerate(plans):
        a,b,c=[map_on(p,g,sorted(old))['per_class'] for p in (old,move,rank)]
        good&={j for j,s in a.items() if s['gt']>=(80 if not i else 12) and b[j]['ap']>s['ap']}
        score&={j for j,s in a.items() if c[j]['ap']>s['ap']}
    return dict(coordinate=sorted(good),confidence=sorted(good&score))


def stats(p,g,ids):
    m=evaluate(p,g,ids);return {k:m[k] for k in ['primary','alternative','ap50','ap75','ap90']}


def run(ci=True):
    gt=truth();meta=read(WV/'fold0/images.json');scenes={n:r['scene_group'] for n,r in meta.items()}
    sets={};data={};report=dict(route=ROUTE,split=sha(SPLIT),implementation=sha(Path(__file__).with_name('cp55_route.py')),runs={})
    for tag in ['two400','three53']:
        p=read(BUILD/'fold0'/f'{tag}.json');q=read(DEST/f'cp37-{tag}.json')
        sets[tag]=p,q;data[tag]=(p,transfer(p,q,dict(coordinate=range(12),confidence=[])),transfer(p,q,dict(coordinate=[],confidence=range(12))))
    rule=choose(list(data.values()),gt);print('all',rule,flush=True);assert rule==ROUTE
    cross={k:{} for k in data};rules=[]
    for f in range(5):
        held={n for n,r in meta.items() if r['inner_fold']==f};fit=set(meta)-held
        assert not {scenes[n] for n in fit}&{scenes[n] for n in held}
        train=[[{n:r for n,r in p.items() if n in fit} for p in pack] for pack in data.values()]
        route=choose(train,gt);rules.append(route);print(f,route,flush=True)
        for tag,(p,q) in sets.items():
            sub=lambda x:{n:x[n] for n in sorted(held&set(x))}
            cross[tag].update(transfer(sub(p),sub(q),route))
    report['inner_routes']=rules
    for tag,(p,q) in sets.items():
        bank={'old':p,'fixed':transfer(p,q),'crossfit':cross[tag],'epoch19':transfer(p,read(DEST/f'strong-{tag}.json'))}
        groups=strata(gt) if tag=='two400' else {'all':sorted(p)}
        for key,r in bank.items():
            assert set(p)==set(r) and all(len(r[n])==len(p[n]) for n in p)
            a={k:stats(r,gt,ids) for k,ids in groups.items()}
            a['metric']=map_on(r,gt,sorted(p));a['box_count']=sum(map(len,r.values()))
            print(tag,key,round(a['all']['primary'],6),[round(v['primary'],6) for k,v in a.items() if k in ['far','near']],round(a['all']['alternative'],6),flush=True)
            report['runs'].setdefault(tag,{})[key]=a
        dump(D/'audit.json',report)
    if ci:
        for tag,(p,q) in sets.items():
            prior=np.asarray(bootstrap(p,gt,scenes,return_draws=True))
            for key,r in [('fixed',transfer(p,q)),('crossfit',cross[tag])]:
                v=np.asarray(bootstrap(r,gt,scenes,return_draws=True))-prior
                z=dict(bounds=np.percentile(v,[2.5,97.5]).tolist(),positive=float(np.mean(v>0)))
                print(tag,key,z,flush=True);report['runs'][tag][key]['bootstrap']=z;dump(D/'audit.json',report)
if __name__=='__main__':run()
