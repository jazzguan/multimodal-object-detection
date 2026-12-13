"""Assess mirror, resolution and tiled branches with a common detector threshold."""
from __future__ import annotations
import argparse,json,time
from cp22_data import BUILD,dump
from cp34_pool import combine
from cp36_eval import assess

VIEWS=['1152x704','1152x704f','1408x832','1408x832f','t1152x704']
SETS={'normal':[1,0,0,0,0],'flip':[1,1,0,0,0],'big':[0,0,1,1,0],
      'multi':[1,1,.75,.75,0],'tiles':[1,1,.75,.75,.95],'local':[1,1,0,0,1.0]}


def prepare(folder,ep,name,check=False):
    weights=SETS[name];views=[f'e{ep}/'+v for v,w in zip(VIEWS,weights) if w]
    for key in views:
        spec=folder/'views'/(key+'.info.json')
        if check:
            begin=time.time()
            while not spec.is_file() and time.time()-begin<600:time.sleep(4.)
        assert spec.exists(),spec
    key=f'cp37-e{ep}-{name}'
    cfg=folder/(key+'.config.json')
    if not cfg.exists():combine(folder,key,views,[w for w in weights if w])
    return key


def main(a):
    d=BUILD/a.name
    for name in a.sets:
        key=prepare(d,a.epoch,name,a.wait)
        assess(d,[key],a.weights,a.methods,False)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('--epoch',type=int,required=True)
    p.add_argument('--wait',action='store_true');p.add_argument('--sets',nargs='+',choices=list(SETS),default=list(SETS))
    p.add_argument('--weights',nargs='+',type=float,default=[.85]);p.add_argument('--methods',nargs='+',default=['wbf','location','location_high'])
    main(p.parse_args())
