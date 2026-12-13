"""Measure additional coverage and placement precision for an unseen branch."""
from pathlib import Path
import argparse,json
import numpy as np
from metrics import evaluate_map,_match
from cp22_data import BUILD,SPLIT,sha,dump
from cp22_eval import context,measure,delta_metrics
from cp22_predict import read_predictions
from cp24_rank import overlap
from cp25_geometry import corners,center


def join(a,b):
    # All pairwise IoU values; classes must agree for detection support.
    return overlap(a,b)*(a[:,0,None]==b[None,:,0])


def cover(pred,gt,names):
    hits=[];classes=[];best=[]
    for n in names:
        g=gt[n];p=np.asarray(pred[n],float).reshape(-1,6)[:100]
        m=join(p,g);classes.extend(g[:,0]);best.extend(m.max(0,initial=0))
        used=np.zeros((len(g),3),bool)
        for row in m:
            for i,t in enumerate((.50,.75,.90)):
                available=np.where(used[:,i],0,row)
                if available.max(initial=0)>=t:used[available.argmax(),i]=True
        hits.extend(used)
    return np.array(hits),np.array(classes),np.array(best)


def complement(ref,candidate,gt,names):
    a,labels,u=cover(ref,gt,names);b,_,v=cover(candidate,gt,names)
    return dict(base=a.sum(0).tolist(),candidate=b.sum(0).tolist(),additional=(b&~a).sum(0).tolist(),
                improved=int(((v>u+.05)&(v>.5)).sum()),by_class={int(c):(b&~a)[labels==c].sum(0).tolist() for c in np.unique(labels)})


def evaluate(folder,epoch,tags=('two400','three53')):
    ctx=context();gt,sz,scene,bins=ctx
    config=json.loads((folder/'config.json').read_text());assert config['fold']==0 and config['split_sha']==sha(SPLIT)
    key=folder/f'val{epoch}.json';q=read_predictions(key)
    assert sorted(q)==sorted(gt)
    report={}
    for tag in tags:
        p=read_predictions(BUILD/'cp24-rank'/f'all-65-{tag}.json');names=sorted(p)
        record=complement(p,q,gt,names)
        solo=evaluate_map([q[n] for n in names],[gt[n] for n in names])
        record['solo']=solo
        print(tag,epoch,round(solo['map50_95'],6),'base',record['base'],'H2',record['candidate'],'unique',record['additional'],'better',record['improved'],flush=True)
        report[tag]=record
    dump(folder/f'complement{epoch}.json',report)


if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--name',required=True);cli.add_argument('--epoch',nargs='+',type=int,required=True)
    a=cli.parse_args()
    for e in a.epoch:evaluate(BUILD/a.name,e)
