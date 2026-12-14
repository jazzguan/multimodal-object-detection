"""CP67 paired audit. All predictions come from Train2000 Fold 0, no fitting on the holdout."""
import argparse
import numpy as np
from cp22_data import BUILD, CACHE, SPLIT, sha, split, dump
from cp45_panels import DEST, read, truth, arr, iou
from cp55_route import transfer
from cp51_eval import cover
from cp63_supplement import supplement
from cp65_audit import summarize, difference

RUN=BUILD/'cp67-wevis-f0-v1'
KEYS=('rgb','ir','depth','tri')


def proposals(rows, views):
    # Original coordinates/scores are immutable. Require both appearance and sensor support.
    q=rows
    for a,b in [('tri','ir'),('rgb','depth'),('ir','depth')]:
        q=supplement(q,views[a][:10],views[b][:10])
    assert len(q)<=100 and all(row in q for row in rows)
    return q


def witness(rows,views,keys):
    # Reorder only. A new view must recognize the same class at the same location.
    a=arr(rows)
    if not len(a):return []
    deltas=[]
    for key in keys:
        b=arr(views[key][:30]);same=a[:,None,0]==b[None,:,0]
        overlap=iou(a,b);support=(np.clip((overlap-.3)/.55,0,1)**2)*np.sqrt(b[:,5])
        deltas.append((support*same).max(1,initial=0))
    a[:,5]*=np.exp(.65*(np.mean(deltas,axis=0)-1))
    # Constant factor has no effect on AP. Keep a valid score range.
    return sorted(a.tolist(),key=lambda r:-r[5])


def variants(prior,p):
    out={k:{} for k in ['add','rgb','sensors','tri','all']}
    for n,r in prior.items():
        v={k:p[k][n] for k in KEYS}
        out['add'][n]=proposals(r,v)
        for name,keys in [('rgb',['rgb']),('sensors',['ir','depth']),('tri',['tri']),('all',KEYS)]:
            out[name][n]=witness(r,v,keys)
    return out


def audit(ep):
    assert read(RUN/'config.json')['split']==sha(SPLIT)
    g=truth();assert set(g)==set(split()[2]);m=read(RUN/f'metrics{ep}.json');assert m['epoch']==ep
    sizes={n:r['size'] for n,r in read(CACHE/'holdout.json')['images'].items()}
    p={k:read(RUN/f'{k}-e{ep}.json') for k in KEYS};assert all(set(z)==set(g) for z in p.values())
    out=dict(epoch=ep)
    for tag in ('two400','three53'):
        base=transfer(read(BUILD/'fold0'/f'{tag}.json'),read(DEST/f'cp37-{tag}.json'))
        old=summarize(base,g,sizes);assert abs(old['ap']-{'two400':.571102,'three53':.596289}[tag])<1e-6
        missing=~cover(base,g);hits={k:cover({n:p[k][n][:10] for n in base},g)&missing for k in KEYS}
        sensor=hits['ir']|hits['depth'];rgb=hits['rgb'];tri=hits['tri']
        entry=dict(baseline=old,missing=missing.sum(0).tolist(),top10={k:v.sum(0).tolist() for k,v in hits.items()},
                   only_sensors=(sensor&~(rgb|tri)).sum(0).tolist(),only_tri=(tri&~(sensor|rgb)).sum(0).tolist(),
                   sensor_agreement=(hits['ir']&hits['depth']).sum(0).tolist(),any=(sensor|rgb|tri).sum(0).tolist(),variants={})
        print(tag, 'new top10 any, sensors only, sensor agreement:',entry['any'],entry['only_sensors'],entry['sensor_agreement'],flush=True)
        for k,q in variants(base,p).items():
            z=summarize(q,g,sizes);delta=difference(z,old);added=sum(len(q[n])-len(base[n]) for n in base)
            entry['variants'][k]=dict(result=z,delta=delta,added=added)
            print(tag,k,'AP %.6f common %+.6f delta %+.6f'%(z['ap'],delta['common'],delta['ap']),delta['hits'],'added',added,flush=True)
        out[tag]=entry
    dump(RUN/f'audit{ep}.json',out)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--epoch',type=int,required=True);audit(p.parse_args().epoch)
