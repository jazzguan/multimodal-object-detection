"""Audit final-epoch CP65 vs paired supervision and unchanged H2. Train2000 only."""
import argparse
import numpy as np
from cp22_data import BUILD, CACHE, SPLIT, sha, split, dump
from cp45_panels import DEST, H2, read, truth
from cp55_route import transfer
from cp30_fusion import merge
from cp63_supplement import matches
from pool_metrics import bootstrap, map_on, small_ap75

RUN = BUILD/'cp65-kd-f0-v1'
COMMON = [0,2,3,4,5,6,8,9]


def summarize(p, gt, sizes):
    m = map_on(p,gt,sorted(p))
    return dict(ap=m['map50_95'], ap75=m['map75'], small75=small_ap75(p,gt,sizes),
                common=float(np.mean([m['per_class'][i]['ap'] for i in COMMON])),
                hits=matches(p,gt).tolist(), classes={k:v['ap'] for k,v in m['per_class'].items()})


def difference(a,b):
    delta = {k:a[k]-b[k] for k in ('ap','common','ap75','small75')}
    delta['hits'] = (np.array(a['hits'])-b['hits']).tolist()
    delta['classes'] = {k:v-b['classes'][k] for k,v in a['classes'].items()}
    return delta


def run(epoch, repeats):
    cfg = read(RUN/'config.json')
    assert cfg['split'] == sha(SPLIT) and cfg['init'] == sha(H2/'e19.pt')
    epoch = epoch or cfg['epochs']
    m = read(RUN/f'metrics{epoch}.json')
    g = truth()
    meta, _, va = split()
    assert set(va) == set(g)
    scenes = {n:meta[n]['scene_group'] for n in va}
    sizes = {k:v['size'] for k,v in read(CACHE/'holdout.json')['images'].items()}
    bank = {'h2':read(H2/'val19.json')}
    bank.update({k:read(RUN/f'{k}-e{epoch}.json') for k in ('control','student')})
    assert all(set(v)==set(g) for v in bank.values())
    out = dict(epoch=epoch, split=cfg['split'], repeats=repeats, panels={})
    for tag in ('solo','two400','three53'):
        if tag == 'solo':
            variants = bank
        else:
            prior = transfer(read(BUILD/'fold0'/f'{tag}.json'),read(DEST/f'cp37-{tag}.json'))
            variants = {k:merge(prior,p,weight=.25,confidence=.2,add=.18) for k,p in bank.items()}
        rows = {k:summarize(p,g,sizes) for k,p in variants.items()}
        for k in ('student','control'):
            r = m['results'][k]
            value = r['map50_95'] if tag=='solo' else r['combined'][tag+'-cp55']['ap']
            assert abs(rows[k]['ap']-value)<1e-7
        delta = {k:difference(rows['student'],rows[k]) for k in ('control','h2')}
        if repeats:
            # Same sorted scene IDs, same RNG seed on each call. Resample entire scenes jointly.
            draws = {k:np.array(bootstrap(v,g,scenes,repetitions=repeats,return_draws=True)) for k,v in variants.items()}
            for k in delta:
                delta[k]['interval'] = np.percentile(draws['student']-draws[k],[2.5,97.5]).tolist()
        out['panels'][tag] = dict(results=rows,delta=delta)
        for k,r in delta.items():
            print(tag,'student minus',k,*(round(r[i],6) for i in ('ap','common','ap75','small75')),r['hits'],r.get('interval'),flush=True)
    dump(RUN/f'audit{epoch}.json',out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--epoch',type=int)
    parser.add_argument('--repeats',type=int,default=500)
    run(**vars(parser.parse_args()))
