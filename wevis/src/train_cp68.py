"""Fit on out-of-fold Train2000 detections only. No access to test predictions."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
from cp68 import boxes, features, fit, predict, update, np
from cp45_panels import read,truth,BUILD,DEST,H2,WV,evaluate,_match
from cp22_data import dump
from cp55_route import transfer

OUT=BUILD/'cp68'
MODES=[('quality',.45),('joint',.35),('joint',.65)]


def targets(a,t):
    hit=np.zeros((len(a),10))
    for k in np.unique(a[:,0]):
        hit[a[:,0]==k]=_match(a[a[:,0]==k],t[t[:,0]==k])
    return hit


def run():
    g=truth()
    meta=read(WV/'fold0/images.json')
    two=read(BUILD/'fold0/two400.json')
    three=read(BUILD/'fold0/three53.json')
    banks={'two':two,'three':three,
           'cp55_400':transfer(two,read(DEST/'cp37-two400.json')),
           'cp55_53':transfer(three,read(DEST/'cp37-three53.json')),
           'vlm':read(WV/'fold0/vlm_cp21b_area_val400.json')}
    assert len(two)==400 and len(three)==53 and set(three)<=set(two)==set(g)
    ref=read(H2/'cp37-e10-tiles.json')
    assert set(ref)==set(two)
    report={}
    for tag,bank in banks.items():
        m=evaluate(bank,g)
        report[tag]={'base':m}
        print(tag,round(m['primary'],6),flush=True)
    assert abs(report['two']['base']['primary']-.564221)<.000002
    assert abs(report['three']['base']['primary']-.586183)<.000002
    for use_h2 in [False,True]:
        kind='h2' if use_h2 else 'self'
        def design(n,a):
            return features(a,[meta[n]['width'],meta[n]['height']],ref[n] if use_h2 else None)
        tr={n:(design(n,boxes(v)),targets(boxes(v),g[n])) for n,v in two.items() if v}
        def train(held):
            forbidden={meta[n]['scene_group'] for n in held}
            ids=sorted(n for n in tr if meta[n]['scene_group'] not in forbidden)
            assert not forbidden.intersection(meta[n]['scene_group'] for n in ids)
            return fit(*(np.vstack(col) for col in zip(*(tr[n] for n in ids))))
        models={i:train([n for n in two if meta[n]['inner_fold']==i]) for i in range(5)}
        strict=train(three)
        dump(OUT/f'{kind}.json',train([]))
        for tag,bank in banks.items():
            probs={}
            for n,v in bank.items():
                if v:
                    model=strict if len(bank)==53 else models[meta[n]['inner_fold']]
                    probs[n]=predict(design(n,boxes(v)),model)
            a0=report[tag]['base']
            for mode,alpha in MODES:
                key=f'{kind}-{mode}-{alpha}'
                q={n:update(boxes(v),probs[n],mode,alpha) if v else [] for n,v in bank.items()}
                m=evaluate(q,g)
                report[tag][key]=m
                print(tag,key,round(m['primary'],6),*[round(m[k]-a0[k],5) for k in ('primary','alternative','ap50','ap75')],flush=True)
                dump(OUT/f'{tag}-{key}.json',q)
            dump(OUT/'scores.json',report)


if __name__=='__main__':
    run()
