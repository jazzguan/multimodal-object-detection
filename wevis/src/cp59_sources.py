"""Analyse test-free error attribution by group and annotation style."""
from cp45_panels import read,truth,arr,BUILD,WV,CACHE,DEST,dump,iou,np
from cp53_bias import src
from cp55_route import transfer
from pool_metrics import map_on
from metrics import _match

D=BUILD/'cp59'

def user_sets(tag):
    raw=read(BUILD/'fold0'/f'{tag}.json')
    s={name:read(DEST/f'{name}-{tag}.json') for name in ['cp25','cp37','strong']}
    s['cp44']=read(BUILD/'cp44'/f'{tag}-pred.json');s['cp55']=transfer(raw,s['cp37'])
    s['cp57']=read(BUILD/'cp57'/('h19-two400.json' if tag=='two400' else 'h19-strict53.json'))
    s['cp58']=read(BUILD/'cp58'/f'h19-{tag}-joint.json')
    return {'base':raw,**s}


def decompose(raw,gt,meta):
    store={};errors={};target=[]
    for c in range(12):
        all_rows=[];ng=0
        for n in sorted(raw):
            a=arr(raw[n]);b=a[a[:,0]==c];g=gt[n];t=g[g[:,0]==c];ng+=len(t)
            solo=iou(b,t);peak=solo.max(1,initial=0);other=iou(b,g[g[:,0]!=c]).max(1,initial=0)
            best=solo.max(0,initial=0);also=iou(a[a[:,0]!=c],t).max(0,initial=0)
            for j,row in enumerate(t):target.append((n,c,j,float(best[j]),float(also[j]),float(np.sqrt(np.prod(row[3:]*meta[n]['size'])))))
            hits=_match(b,t);anygt=len(t)>0
            for j,r in enumerate(b):
                why='hit' if hits[j,0] else 'duplicate' if peak[j]>=.5 else 'near' if peak[j]>=.15 else 'other' if other[j]>=.5 else 'empty' if not anygt else 'extra'
                all_rows.append((float(r[5]),n,j,why,int(hits[j].sum()),float(peak[j]),float(other[j])))
        all_rows.sort(key=lambda r:-r[0]);top=all_rows[:ng];cnt={k:sum(row[3]==k for row in top) for k in ('hit','duplicate','near','other','empty','extra')}
        misses=[r for r in target if r[1]==c and r[3]<.5];cnt.update(gt=ng,miss=len(misses),wrong=sum(row[4]>=.5 for row in misses),low75=sum(row[4]<6 for row in top if row[3]=='hit'))
        store[c]=cnt;errors[c]=[row for row in top if row[3]!='hit']
    return dict(summary=store,errors=errors,targets=target)

def run():
    gt=truth();meta=read(CACHE/'holdout.json')['images'];pred=user_sets('two400');doc=decompose(pred['base'],gt,meta)
    print('class TP duplicate near other empty extra GT miss wrong low75')
    for c,r in doc['summary'].items():print(c,*r.values())
    groups={k:[n for n in gt if src(n)==k] for k in ['hd','sd','long','H','S']}
    for sub,ids in groups.items():
        m={k:map_on(p,gt,sorted(ids)) for k,p in pred.items()};v=m['base']['map50_95'];print(sub,len(ids),round(v,4),np.round([r['map50_95']-v for r in m.values()],4));doc[sub]=m
    dump(D/'breakdown.json',doc)
if __name__=='__main__':run()
