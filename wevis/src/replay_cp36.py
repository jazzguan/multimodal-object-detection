"""Deterministic CPU replay from the original prediction banks and new H2 outputs."""
from pathlib import Path
from zipfile import ZipFile
import hashlib,json,gzip
import numpy as np
from replay_release import (ROOT,ReleasePool,load_predictions,python_fuse,aligned,
                            xclass_suppress,read_json,replay)
from replay_cp25 import ranked,load_bank,deliver,txt_hash,parse
from cp35_cross import fuse
from cp36_mix import prepare,mix


def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def sources(root):
    recipe=read_json(root/'recipe.json');sizes=read_json(root/'sizes.json')
    names=sorted(sizes);assert len(names)==1000
    bank=load_predictions(root,recipe['sha256'],sizes)
    pool=ReleasePool(sizes,recipe['cp14'],bank);spec=recipe['cp21b']
    views=dict.fromkeys(['b_highres','b_mirror','b_reverse'],spec['point'])
    raw,_=pool.predict(names,5,(1.,1.),additions=views,fuse_fn=python_fuse)
    knots=spec['calibration'];leg=aligned(raw,names,knots['source'],knots['target'])
    det=xclass_suppress(bank['cp18a'],names)[0]
    return leg,bank['teammate'],det,sizes


def ordered(raw,rank_folder,edge_file):
    ranked_rows=ranked(raw,rank_folder);e=load_bank(edge_file,raw)
    pred={};offsets={}
    for n,r in ranked_rows.items():
        perm=sorted(range(len(r)),key=lambda j:-r[j][5])
        pred[n]=[r[j] for j in perm];offsets[n]=e[n][perm]
    return pred,offsets


def materialize(folder,manifest,base,rank_folder,release):
    with ZipFile(base) as f:
        assert txt_hash(f)==manifest['base_txt']
        raw=parse(f)
    leg,teammate,det,sizes=sources(release);names=sorted(sizes)
    assert sorted(raw)==names
    source=folder/'detector.json.gz';assert digest(source)==manifest['detector']
    h2=json.loads(gzip.decompress(source.read_bytes()));assert sorted(h2)==names
    wbf=fuse(leg,teammate,det,h2,names,**manifest['settings'])
    mix_cfg=manifest['mix']
    if not mix_cfg['move'] and not mix_cfg['rank']:return wbf
    assert digest(folder/'edges.npz')==manifest['edges']
    assert digest(rank_folder/'ranker.json')==manifest['ranker']
    prior,shifts=ordered(raw,rank_folder,folder/'edges.npz')
    features=prepare(raw,prior,shifts,wbf,h2,sizes)
    return mix(wbf,features,**mix_cfg)


def run():
    root=ROOT/'cp36';out=ROOT/'build';replay(out)
    manifest=read_json(root/'manifest.json')
    pred=materialize(root,manifest,out/'47/results.zip',ROOT/'cp24',ROOT/'release')
    assert len(pred)==1000 and max(map(len,pred.values()))<=100
    assert sum(map(len,pred.values()))==manifest['boxes']
    h=deliver(pred,out/'results.zip')
    if h!=manifest['submission_txt']:raise ValueError('Generated TXT contents differ')
    print('Verified:',manifest['name'],len(pred),'TXT files,',manifest['boxes'],'boxes')
    print('TXT digest',h,'ZIP digest',digest(out/'results.zip'))


if __name__=='__main__':run()
