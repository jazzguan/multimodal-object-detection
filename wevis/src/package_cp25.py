"""Package the fixed e12 geometric+quality candidate using real data evidence."""
from zipfile import ZipFile
import numpy as np
import sys
from cp22_data import ROOT,BUILD,WV,sha,dump
from cp22_predict import correct,raw_outputs
from package_cp22 import emit
from package_cp24 import BASE,load_json
from cp25_scale_eval import inputs,offsets
from cp22_eval import context,measure,delta_metrics
from cp24_interval import paired
from replay_cp25 import parse,ranked,txt_hash
from cp25_geometry import adjust

NAME='CP25-E12-57411'
RANK_PATH=BUILD/'CP24-R65-56938/export'
MODEL=BUILD/'dino-edge-v1/ema12.pt'
CACHE=BUILD/'cp25-e12/official-evidence.json'
CFG=dict(mode='flat',amount=.5,quality=1.,risk=False)


def validate():
    ctx=context();checks={}
    report=load_json(BUILD/'cp25-e12/joint.json')
    prior=load_json(BUILD/'cp25-e12/assessment.json')
    assert prior['models']['dino-edge-v1-ema12']['checkpoint_sha256']==sha(MODEL)
    for tag in ('two400','three53'):
        base,r,control=inputs(ctx,tag);off=offsets('12',tag)
        updated=adjust(r,ctx[1],off,**CFG);stats=measure(updated,ctx)
        assert abs(stats['map50_95']-report[tag]['half_q']['metrics']['map50_95'])<1.e-10
        rank={n:sorted(rows,key=lambda v:-v[5]) for n,rows in r.items()}
        checks[tag]=dict(metrics=stats,vs47=delta_metrics(stats,control),vs24=delta_metrics(stats,measure(rank,ctx)),
                         interval47=paired(base,updated,ctx),interval24=paired(rank,updated,ctx))
        print(tag,stats['map50_95'],checks[tag]['interval47'],checks[tag]['interval24'],flush=True)
    return checks


def package():
    checks=validate()
    dest=BUILD/NAME;dest.mkdir(exist_ok=True)
    with ZipFile(BASE) as z:
        p=parse(z);h=txt_hash(z)
    assert h==load_json(WV/'release/recipe.json')['outputs']['47']['txt_sha256']
    config=dict(base_txt=h,weight=sha(MODEL),settings=CFG,validation=checks,origin=sha(BASE),
        ranker=sha(RANK_PATH/'ranker.json'),recipe='CP25 e12 half_q + CP24 all-65',
        sources={f:sha(WV/'src'/f) for f in ['train_cp25.py','cp25_precise.py','cp25_geometry.py','cp25_joint.py','cp22_predict.py']})
    dump(dest/'decision.json',config)
    if not CACHE.exists():dump(CACHE,dict(base_txt=h,weight=sha(MODEL),outputs=raw_outputs(p,MODEL,test=True)))
    evidence=load_json(CACHE);assert evidence['base_txt']==h and evidence['weight']==sha(MODEL)
    d=evidence['outputs'];names=sorted(p);assert names==sorted(d)
    np.savez_compressed(dest/'edges.npz',names=np.array(names),counts=np.array([len(p[n]) for n in names]),
                        offsets=np.array([row for n in names for row in d[n]],float))
    sizes=load_json(WV/'release/sizes.json')
    r=ranked(p,RANK_PATH)
    q=adjust(r,sizes,d,**CFG)
    independent=correct(r,d,blend=.5,quality=1.)
    for n in names:
        np.testing.assert_allclose(q[n],independent[n],rtol=0,atol=1.e-12)
    out=dest/'results.zip'
    emit(q,out,p)
    sys.path.insert(0,str(ROOT))
    from competition import verify_archive
    verify_archive(out)
    with ZipFile(out) as z:
        config.update(submission_txt=txt_hash(z),result_sha=sha(out),images=len(q),boxes=sum(map(len,q.values())),bytes=out.stat().st_size)
    dump(dest/'manifest.json',config)
    print('DONE',out,config['result_sha'],flush=True)

if __name__=='__main__':package()
