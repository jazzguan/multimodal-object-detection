"""Make CP35 / CP36 after validation, from matched validation and deployment views."""
from __future__ import annotations
import argparse,gzip,sys,json
from zipfile import ZipFile
from pathlib import Path
import numpy as np
from cp22_data import BUILD,SPLIT,sha,dump,ROOT,WV
from cp22_predict import read_predictions,raw_outputs
from cp36_eval import controls,context,variations,CASES,mix,measure,delta_metrics,paired,record
from package_cp24 import BASE,load_json
from package_cp25 import RANK_PATH
from replay_cp36 import parse,txt_hash,materialize,deliver

EDGE=BUILD/'scaled26-v1/ema18.pt'
PREP=BUILD/'cp26-e18'


def edge_cache(batch=40):
    cache=PREP/'official-evidence.npz';spec=cache.with_suffix('.meta.json')
    assert load_json(PREP/'assessment.json')['models']['scaled26-v1-ema18']['checkpoint_sha256']==sha(EDGE)
    with ZipFile(BASE) as z:raw=parse(z);base_hash=txt_hash(z)
    assert base_hash==load_json(WV/'release/recipe.json')['outputs']['47']['txt_sha256']
    config=dict(weights=sha(EDGE),base_txt=base_hash,flip=True,source=sha(WV/'src/cp22_predict.py'))
    if cache.is_file() and spec.is_file():
        old=load_json(spec);assert old['spec']==config and sha(cache)==old['sha']
        return cache
    data=raw_outputs(raw,EDGE,test=True,batch=batch);names=sorted(raw)
    offsets=np.asarray([r for n in names for r in data[n]],float);assert offsets.shape==(38923,9)
    assert np.isfinite(offsets).all()
    np.savez_compressed(cache,names=np.array(names),counts=np.array([len(raw[n]) for n in names]),offsets=offsets)
    dump(spec,dict(spec=config,sha=sha(cache)));return cache


def decision(a):
    folder=BUILD/a.name;cfg=load_json(folder/'config.json')
    assert cfg['split_sha']==sha(SPLIT) and cfg['fold']==0
    val=folder/(a.key+'.json');h2=read_predictions(val)
    ctx=context();assert set(h2)==set(ctx[0]);stats={}
    settings=dict(weight=a.weight,threshold=.70,power=1.45,cut=.07,cpw=.5)
    mix_cfg=CASES[a.method]
    for tag,data in controls(ctx).items():
        p,patch=variations(data,h2,settings,ctx)
        pred=mix(p,patch,**mix_cfg);ref=data[5];m=measure(pred,ctx);d=delta_metrics(m,data[-1])
        rec=record(dict(metrics=m,delta=d),data[-1]);rec.update(metrics=m,delta24=d,delta47=delta_metrics(m,data[-2]),
                        vs24=paired(ref,pred,ctx),vs47=paired(data[4],pred,ctx))
        stats[tag]=rec
        print('decision',tag,m['map50_95'],rec['no_uav'],rec['vs24'],flush=True)
    if a.key.startswith('val'):
        epoch=int(a.key[3:]);spec=dict(views=[f"e{epoch}/{cfg['width']}x{cfg['height']}"],weights=[1.],full_image=True)
    else:
        recorded=load_json(folder/(a.key+'.config.json'))
        spec={k:recorded[k] for k in ['views','weights','threshold','hashes']}
    with ZipFile(BASE) as z:h=txt_hash(z)
    assert h==load_json(WV/'release/recipe.json')['outputs']['47']['txt_sha256']
    plan=dict(name=a.output,directory=a.name,key=a.key,method=a.method,validation=stats,detector_config=cfg,view_config=spec,
              base_txt=h,settings=settings,mix=mix_cfg,val_sha=sha(val),ranker=sha(RANK_PATH/'ranker.json'),edge_weight=sha(EDGE))
    target=BUILD/a.output/'decision.json'
    if target.exists() and load_json(target)!=json.loads(json.dumps(plan)):raise ValueError('New recipe requires new folder')
    dump(target,plan)
    print('frozen',target,flush=True)


def new_detector(plan):
    d=BUILD/plan['directory'];cfg=plan['view_config'];key=plan['key']
    assert sha(d/(key+'.json'))==plan['val_sha']
    for view in cfg['views']:
        p=d/'test'/(view+'.json');meta=load_json(p.with_suffix('.info.json'));spec=meta['spec']
        assert spec['test'] and meta['sha256']==sha(p) and spec['n']==1000 and spec['view']==view.split('/')[1]
        if cfg.get('full_image'):
            assert spec['cut']==.002 and spec['top']==100 and spec['epoch']==int(key[3:])
            import torch
            path=d/f"e{spec['epoch']}.pt";assert sha(path)==spec['checksum']
            state=torch.load(path,map_location='cpu',weights_only=True)
            assert state['epoch']==spec['epoch'] and state['config']==plan['detector_config']
        else:
            old=d/'views'/(view+'.json');v=load_json(old.with_suffix('.info.json'))
            assert cfg['hashes'][view]==sha(old)==v['sha256']
            assert spec==dict(v['spec'],test=True,n=1000)
    if cfg.get('full_image'):return read_predictions(p)
    from cp34_pool import combine
    return combine(d,key,cfg['views'],cfg['weights'],test=True,threshold=cfg['threshold'])


def package(output):
    target=BUILD/output;plan=load_json(target/'decision.json')
    assert plan['name']==output
    h2=new_detector(plan);assert len(h2)==1000
    detector=target/'detector.json.gz'
    detector.write_bytes(gzip.compress(json.dumps(h2,separators=(',',':'),allow_nan=False).encode(),mtime=0))
    manifest=dict(plan,detector=sha(detector))
    if plan['mix']['rank'] or plan['mix']['move']:
        assert plan['edge_weight']==sha(EDGE)
        path=target/'edges.npz';path.write_bytes(edge_cache().read_bytes());manifest['edges']=sha(path)
    pred=materialize(target,manifest,BASE,RANK_PATH,WV/'release')
    out=target/'results.zip';temp=target/'results.tmp';txt=deliver(pred,temp)
    if out.exists() and sha(out)!=sha(temp):raise ValueError('Different results in same folder')
    temp.replace(out)
    sys.path.insert(0,str(ROOT));from competition import verify_archive
    verify_archive(out)
    with ZipFile(out) as z:
        parsed=parse(z);assert len(parsed)==1000 and all(len(parsed[n])==len(pred[n])<=100 for n in pred)
    manifest.update(result_sha=sha(out),images=len(pred),boxes=sum(map(len,pred.values())),submission_txt=txt,bytes=out.stat().st_size)
    dump(target/'manifest.json',manifest)
    print('verified',out,manifest['boxes'],manifest['result_sha'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['decision','edges','package'])
    p.add_argument('--output');p.add_argument('--name');p.add_argument('--key');p.add_argument('--weight',type=float,default=.85)
    p.add_argument('--method',choices=list(CASES),default='wbf');p.add_argument('--batch',type=int,default=40)
    p.add_argument('--memory',type=float,help='Fraction of total memory allowed for simultaneous edge inference')
    a=p.parse_args()
    if a.memory:
        import torch
        torch.cuda.set_per_process_memory_fraction(a.memory)
    if a.stage=='decision':decision(a)
    elif a.stage=='edges':print(edge_cache(a.batch))
    else:package(a.output)
