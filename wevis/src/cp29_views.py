"""Scene holdout multi-view inference, metrics and fusion for CP29."""
from __future__ import annotations
import argparse, json, time
import numpy as np
import torch
from cp22_data import BUILD, SPLIT, sha, dump, CACHE, split, labels
from cp29_specialist import PointDetector, collection, val
from metrics import evaluate_map


def raw(tag, fold, step, views):
    d=BUILD/f'cp29-{tag}-f{fold}'
    if not all((d/'views'/f'{step}-{z:g}-{f}.json').exists() for z,f in views):
        p=d/f'step{step}.pt'
        s=torch.load(p, map_location='cpu',weights_only=True)
        a=s['config']
        assert a['fold']==fold and s['step']==step and a['split_sha']==sha(SPLIT)
        model=PointDetector(False,a['rgb']);model.load_state_dict(s['net'],strict=True)
        model.to(device='cuda',memory_format=torch.channels_last).eval()
        ds=collection(fold,'val')
        for z,f in views:
            dest=d/'views'/f'{step}-{z:g}-{f}.json'
            if dest.exists():continue
            pred=val(model,ds,z,bool(f),batch=4 if z<=2 else 2)
            dump(dest,pred)
            print(tag,fold,step,z,f,len(pred),sum(map(len,pred.values())),flush=True)


def run(a):
    torch.set_num_threads(3)
    views=[(z,f) for z in a.scales for f in (0,1)]
    for step in a.step:
        for fold in a.fold:raw(a.tag,fold,step,views)


if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--tag',default='tri')
    cli.add_argument('--step',nargs='+',type=int,default=[1600])
    cli.add_argument('--fold',nargs='+',type=int,default=range(5))
    cli.add_argument('--scales',nargs='+',type=float,default=[1.5,2.,2.5,3.])
    run(cli.parse_args())
