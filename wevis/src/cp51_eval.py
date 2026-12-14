"""Paired CP51 holdout analysis: same detector, same resize, same fusion and controls."""
import argparse,json, numpy as np
from cp45_panels import BUILD,H2,DEST,read,truth,evaluate,dump,arr,iou,WV
from cp30_fusion import merge
from pool_metrics import map_on
from cp51_compact import D
from cp22_data import SPLIT,sha


def cover(p,gt):
    vals=[]
    for n in sorted(p):
        a=arr(p[n]);g=gt[n];q=iou(a,g)*(a[:,None,0]==g[None,:,0]);vals.extend(q.max(0,initial=0))
    return np.array(vals)[:,None]>=np.array([.5,.75,.9,.95])


def row(pred,ref,g):
    ids=sorted(pred);m=map_on(pred,g,ids);before=map_on(ref,g,ids);a=cover(pred,g);b=cover(ref,g)
    c={k:t['ap']-before['per_class'][k]['ap'] for k,t in m['per_class'].items()}
    return dict(mAP=m['map50_95'],delta=[m[k]-before[k] for k in ('map50_95','map50','map75')],gain=(a&~b).sum(0).tolist(),loss=(b&~a).sum(0).tolist(),by_class=c)


def report(folder,epoch):
    cfg=read(folder/'config.json');assert cfg['split']==sha(SPLIT) and cfg['init']==19
    g=truth();old=read(H2/'val19.json');fresh=read(folder/f'val{epoch}.json');assert set(old)==set(fresh)==set(g)
    data={'single':row(fresh,old,g)}
    for tag in ('two400','three53'):
        p=read(BUILD/'fold0'/(tag+'.json'));m=merge(p,fresh,weight=.23,confidence=.16,add=.20);base=merge(p,old,weight=.23,confidence=.16,add=.20)
        data[tag]=row(m,p,g);data['paired_'+tag]=row(m,base,g)
        a=cover({n:fresh[n] for n in p},g);b=cover(p,g);data[tag]['extra']=(a&~b).sum(0).tolist()
    print(epoch,round(data['single']['mAP'],6),*[k+'='+str(round(x['delta'][0],6)) for k,x in data.items() if k!='single'],data['single']['gain'],data['single']['loss'],flush=True)
    dump(folder/f'paired{epoch}.json',data);return data

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',default='wevis-h2-f0-v1');p.add_argument('--epochs',nargs='+',type=int);a=p.parse_args();d=D/a.name
    for i in (a.epochs or sorted(int(p.stem[3:]) for p in d.glob('val*.json'))):report(d,i)
