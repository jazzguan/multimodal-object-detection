"""Compare fixed H2 integration hypotheses on both deployment controls."""
import argparse,json
from cp22_eval import context,measure,delta_metrics
from cp22_predict import read_predictions
from cp22_data import BUILD,dump,sha,SPLIT
from cp30_fusion import merge

CONFIG={
    'coords':dict(weight=.22,confidence=0,add=0),
    'score':dict(weight=0,confidence=.22,add=0),
    'novel':dict(weight=0,confidence=0,add=.35),
    'soft':dict(weight=.12,confidence=.12,add=.22),
    'medium':dict(weight=.22,confidence=.22,add=.35),
    'strong':dict(weight=.36,confidence=.36,add=.50),
}


def evaluate(tag,epochs):
    ctx=context();d=BUILD/tag
    cfg=json.loads((d/'config.json').read_text());assert cfg['fold']==0 and cfg['split_sha']==sha(SPLIT)
    for data in ('three53','two400'):
        p=read_predictions(BUILD/'cp24-rank'/('all-65-'+data+'.json'));base=measure(p,ctx)
        for epoch in epochs:
            q=read_predictions(d/f'val{epoch}.json');assert set(q)==set(ctx[0])
            results={}
            for key,c in CONFIG.items():
                f=merge(p,q,**c);m=measure(f,ctx);delta=delta_metrics(m,base)
                results[key]=dict(config=c,metrics=m,delta=delta)
                print(epoch,data,key,round(m['map50_95'],6),*[round(delta[k],5) for k in ('map50_95','map75','small_ap75','gt_weighted')],flush=True)
            dump(d/f'blend-{data}-e{epoch}.json',dict(base=base,tests=results))


if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--name',required=True);cli.add_argument('--epoch',nargs='+',type=int,required=True)
    a=cli.parse_args();evaluate(a.name,a.epoch)
