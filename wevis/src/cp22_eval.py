"""Locked WeVis Fold 0 comparisons on CP21b + CP18a and the clean TM intersection."""
from __future__ import annotations
from pathlib import Path
import argparse
import json
import time
import numpy as np
from cp22_data import BUILD, ROOT, WV, SPLIT, sha, split, dump
from cp22_refiner import load_index
from cp22_predict import read_predictions, raw_outputs, correct
from cp20_cp21a_validate import cross, DET
from cp20_phase45_calibration import xclass_suppress
from cp20_area_rerank import rerank_area
from fuse_teammate import load_val_json, read_gt
from replay_release import python_fuse
from run_cp20_cross import aligned
from pool_metrics import dashboard, bootstrap, map_on

FOLD=WV/'fold0'
TM_PATH=FOLD/'tm_val77_cut013.json'


def clean_names():
    groups=json.loads((FOLD/'manifest.json').read_text())['subsets']
    common,clean=sorted(groups['77']),sorted(groups['53'])
    original=ROOT/'work/splits-coco-goal/train.json'
    if original.exists():
        meta,_,val=split()
        train_ids={Path(r['file_name']).stem for r in json.loads(original.read_text())['images']}
        seen={meta[n]['scene_group'] for n in train_ids}
        if sorted(set(val)-train_ids)!=common or sorted(n for n in val if meta[n]['scene_group'] not in seen)!=clean:
            raise ValueError('Unexpected TM split')
    return common,clean


def build_controls(vlm_file,cp_file,*,calibrated=False,suppressed=False,tm_path=TM_PATH):
    raw=read_predictions(vlm_file)
    det=read_predictions(cp_file)
    names=sorted(split()[2])
    if sorted(raw)!=names or sorted(det)!=names:raise ValueError('Require all 400 WeVis validation images')
    cfg=json.loads((WV/'release/recipe.json').read_text())['cp21b']
    cal=cfg['calibration']
    leg=raw if calibrated else aligned(raw,names,cal['source'],cal['target'])
    cp=det if suppressed else xclass_suppress(det,names)[0]
    common,clean=clean_names()
    tm=read_predictions(tm_path) if tm_path.resolve()==TM_PATH.resolve() else load_val_json(tm_path,'xyxy')
    assert set(tm).intersection(names)==set(common)
    def combo(ids,tm_rows):
        packed=cross(leg,tm_rows,cp,ids,DET['s'],fuse_fn=python_fuse)[0]
        return rerank_area(packed,cfg['cross_alpha'])
    return {'two400':combo(names,None),'three53':combo(clean,tm)}


def context():
    meta=json.loads((FOLD/'images.json').read_text())
    gt={n:read_gt(ROOT/'data/Train2000/labels'/(n+'.txt')).astype(np.float32).astype(float) for n in meta}
    sizes={n:[r['width'],r['height']] for n,r in meta.items()}
    scenes={n:r['scene_group'] for n,r in meta.items()}
    bins=[sorted(n for n,r in meta.items() if r['inner_fold']==f) for f in range(5)]
    if sum(len(set(scenes[n] for n in fold)) for fold in bins)!=310 or sum(map(len,bins))!=400:
        raise ValueError('Expected disjoint scene folds')
    return gt,sizes,scenes,bins


def measure(pred,ctx):
    gt,sizes,scenes,folds=ctx
    metrics=dashboard(pred,gt,sizes)
    metrics['n']=len(pred)
    metrics['boxes']=sum(map(len,pred.values()))
    metrics['folds']=[map_on(pred,gt,sorted(set(f)&pred.keys()))['map50_95'] for f in folds]
    ap=[k['ap'] for k in metrics['per_class'].values() if k]
    metrics['noTri']=float(np.mean([k['ap'] for i,k in metrics['per_class'].items() if k and i!=11]))
    assert abs(np.mean(ap)-metrics['map50_95'])<1e-8
    return metrics


def reference(pred,tag,ctx):
    gt,sz,scene,folds=ctx
    expected={ 'two400':(.56422,.60826,.23691), 'three53':(.58618,.65584,.14031)}
    expected_names={'two400':set(gt),'three53':set(clean_names()[1])}
    if set(pred)!=expected_names[tag]:raise ValueError(tag+' image mismatch')
    m=measure(pred,ctx)
    vals=tuple(m[k] for k in ('map50_95','map75','small_ap75'))
    print(tag,'raw mAP, AP75, small AP75',vals,flush=True)
    if not np.allclose(vals,expected[tag],rtol=0,atol=5.1e-6):
        raise ValueError(f'{tag}: expected {expected[tag]}, check box format, score calibration, fold and NMS')
    return m


def delta_metrics(m,control):
    delta={k:m[k]-control[k] for k in ('map50_95','map50','map75','small_ap75','noTri','common9','gt_weighted','360p','1080p') if m[k] is not None}
    delta['folds']=[float(i-j) for i,j in zip(m['folds'],control['folds'])]
    return delta


def inside_scene_experiment(a):
    ctx=context()
    out=BUILD/a.name
    out.mkdir(parents=True,exist_ok=True)
    if a.vlm and a.detector:
        controls=build_controls(a.vlm,a.detector,calibrated=a.calibrated,suppressed=a.suppressed,tm_path=a.tm)
    elif a.two and a.three:
        controls={'two400':read_predictions(a.two),'three53':read_predictions(a.three)}
    else:raise ValueError('Provide raw VLM and detector files, or the pre-fused validation controls')
    report={'split_sha256':sha(SPLIT),'baselines':{},'models':{},'inputs':{key:sha(getattr(a,key)) for key in ('vlm','detector','two','three','tm') if getattr(a,key) and getattr(a,key).is_file()}}
    for tag,pred in controls.items():
        report['baselines'][tag]=reference(pred,tag,ctx)
    for tag,pred in controls.items():
        dump(out/(tag+'.json'),pred)
    dump(out/'controls.json',report)
    for checkpoint in a.checkpoint:
        run=checkpoint.parent.name+'-'+checkpoint.stem
        summary={'checkpoint_sha256':sha(checkpoint),'measurements':{}}
        report['models'][run]=summary
        for tag,pred in controls.items():
            m0=report['baselines'][tag]
            result=summary['measurements'][tag]={}
            cache=out/(tag+'-'+run+'.offsets.json')
            key=sha(checkpoint)+'-'+__import__('hashlib').sha256(json.dumps(pred).encode()).hexdigest()+'-'+sha(Path(__file__).with_name('cp22_predict.py'))
            raw=json.loads(cache.read_text()) if cache.exists() else {}
            if raw.get('key')!=key:
                start=time.time()
                offsets=raw_outputs(pred,checkpoint)
                raw={'key':key,'seconds':time.time()-start,'offsets':offsets}
                dump(cache,raw)
            for label,kw in [('half',dict(blend=.5)),('quarter',dict(blend=.25)),('three_quarters',dict(blend=.75)),
                             ('adaptive',dict(blend=.5,adaptive=True)),('quality',dict(blend=0.,quality=2.)),
                             ('both',dict(blend=.5,quality=2.))]:
                updated=correct(pred,raw['offsets'],**kw)
                m=measure(updated,ctx)
                d=delta_metrics(m,m0)
                result[label]={'config':kw,'metrics':m,'delta':d}
                print(run,tag,label,*(f'{x:.6f}' for x in (m['map50_95'],d['map50_95'],d['map75'],d['small_ap75'])),
                      'scene groups',','.join(f'{x:+.4f}' for x in d['folds']),flush=True)
                if label==a.interval:
                    original=np.array(bootstrap(pred,ctx[0],ctx[2],return_draws=True))
                    candidate=np.array(bootstrap(updated,ctx[0],ctx[2],return_draws=True))
                    result[label]['paired_ci95']=np.percentile(candidate-original,[2.5,97.5]).tolist()
                dump(out/'assessment.json',report)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for field in ('vlm','detector','two','three'):parser.add_argument('--'+field,type=Path)
    parser.add_argument('--tm',default=TM_PATH,type=Path)
    parser.add_argument('--calibrated',action='store_true')
    parser.add_argument('--suppressed',action='store_true')
    parser.add_argument('--name',default='fold0')
    parser.add_argument('--checkpoint',nargs='*',type=Path,default=[])
    parser.add_argument('--interval',help='Method for scene bootstrap, 1000 paired replicates')
    inside_scene_experiment(parser.parse_args())
