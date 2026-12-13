"""Locked scene-CV quality ranker for the exact #47 release. No test-side fitting."""
from cp24_rank import *
from zipfile import ZipFile
import argparse
from cp22_data import ROOT,SPLIT
from cp22_predict import raw_outputs
from cp23_predict import verify_rows
from cp20_area_package import parse
from cp20_phase45_calibration import xclass_suppress
from replay_release import ReleasePool,python_fuse,load_predictions,aligned
from package_cp22 import emit

RANK=BUILD/'cp24-rank'
BASE=WV/'build/47/results.zip'
REFINER=BUILD/'boundary-precision-v2/ema12.pt'
VERIFIER=BUILD/'verify-dino-v1/head16.pt'


def load_json(p):return json.loads(p.read_text(encoding='utf8'))


def load_train():
    ctx=context()
    results=load_json(RANK/'report.json')['tests']['all-65']
    ci=load_json(RANK/'interval.json')
    report=load_json(BUILD/'cp23-fold0/report.json')
    if sha(REFINER)!=report['refiner'] or sha(VERIFIER)!=report['verifier']:raise ValueError('Different visual models')
    data=[]
    leg=read_predictions(FOLD/'vlm_cp21b_cp9_val400.json');det=read_predictions(FOLD/'cp18a_val400_xc.json')
    for i,tag in enumerate(('two400','three53')):
        path=BUILD/'fold0'/(tag+'.json')
        if sha(path)!=report['groups'][tag]['sha256']:raise ValueError(tag)
        p=read_predictions(path);base=reference(p,tag,ctx)
        visual=load_json(BUILD/'cp23-fold0'/(tag+'-evidence.json'))
        d=collect(p,ctx[1],leg,det,visual,ctx[0] if not i else None)
        data.append((p,base,d))
    preds=crossfit(data[0][2],data[1][2],'all',ctx)
    for i,tag in enumerate(('two400','three53')):
        p,base,features=data[i];out=update(p,preds[i],.65)
        stats=measure(out,ctx);delta=delta_metrics(stats,base)
        if abs(delta['map50_95']-results[tag]['delta']['map50_95'])>1e-10:raise ValueError('Reranker drift')
        if delta['map50_95']<=0:raise ValueError(tag)
        if i==0 and (delta['map50_95']<.002 or delta['small_ap75']<=0 or min(delta['folds'])<0 or
                     min(delta['360p'],delta['1080p'],delta['noTri'],ci[tag]['ci95'][0])<=0):
            raise ValueError('Insufficient evidence')
    return data[0][2],results,ci


def inputs():
    folder=WV/'release';recipe=load_json(folder/'recipe.json');sizes=load_json(folder/'sizes.json')
    names=sorted(sizes)
    with ZipFile(BASE) as f:
        from hashlib import sha256
        digest=sha256()
        for n in sorted(f.namelist()):digest.update(n.encode()+b'\0'+f.read(n)+b'\0')
        if digest.hexdigest()!=recipe['outputs']['47']['txt_sha256']:raise ValueError('Rebuild #47')
        p=parse(f)
    sources=load_predictions(folder,recipe['sha256'],sizes)
    pool=ReleasePool(sizes,recipe['cp14'],sources);cp=recipe['cp21b']
    views=dict.fromkeys(('b_highres','b_mirror','b_reverse'),cp['point'])
    raw,_=pool.predict(names,5,(1.,1.),additions=views,fuse_fn=python_fuse)
    k=cp['calibration']
    leg=aligned(raw,names,k['source'],k['target'])
    det=xclass_suppress(sources['cp18a'],names)[0]
    return p,sizes,leg,det


def main(folder):
    from threadpoolctl import threadpool_limits
    from cp23_verifier import PRETRAINED
    with threadpool_limits(limits=2):
        train,stats,intervals=load_train()
        model=fit(matrix(train,'all'),train['y'],21)
    manifest=dict(variant='all-65',fit='Fold 0 two-way predictions, 400 images from 310 scenes; final fit after cross-validation',
                  features='all',blend=.65,seed=21,base_sha=sha(BASE),report_sha=sha(RANK/'report.json'),
                  refiner=sha(REFINER),verifier=sha(VERIFIER),encoder=sha(PRETRAINED),split=sha(SPLIT),
                  validation=stats,intervals=intervals,train_rows=len(train['X']),
                  code={n:sha(WV/'src'/n) for n in ['cp24_rank.py','cp22_predict.py','cp23_predict.py','package_cp24.py']})
    folder.mkdir(parents=True,exist_ok=False)
    dump(folder/'decision.json',manifest)
    print('Reproduced two controls and CV gains; frozen decision',flush=True)
    p,sizes,leg,det=inputs()
    evidence=dict(refiner=raw_outputs(p,REFINER,test=True),verifier=verify_rows(p,VERIFIER,test=True))
    dump(folder/'test-evidence.json',evidence)
    features=collect(p,sizes,leg,det,evidence)
    assert not len(features['y'])
    with threadpool_limits(limits=2):
        scores=model.predict(matrix(features,'all')).clip(0,1)
    result=update(p,scores,.65)
    if not np.isfinite(scores).all():raise ValueError('Nonfinite scores')
    dest=folder/'results.zip'
    emit(result,dest,p)
    from collections import Counter
    with ZipFile(dest) as f:got=parse(f)
    for n,rows in got.items():
        if Counter(tuple(r[:5]) for r in rows)!=Counter(tuple(r[:5]) for r in p[n]):raise ValueError('Changed geometry')
    manifest.update(images=len(result),boxes=sum(map(len,result.values())),result_sha=sha(dest),bytes=dest.stat().st_size)
    dump(folder/'manifest.json',manifest)
    print('DONE',dest,manifest['result_sha'],flush=True)

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--name',default='CP24-R65-56938')
    main(BUILD/cli.parse_args().name)
