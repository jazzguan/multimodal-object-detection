from cp60_verify import D,BUILD,read,np,map_on,truth,arr,dump,sha,SPLIT
from pool_metrics import small_ap75
from cp22_data import CACHE


def adjust(p,v):
    result={};i=0
    for n in sorted(p):
        a=arr(p[n]);gain=v[i:i+len(a)];i+=len(a);s=a[:,5].copy()
        b=s*np.exp(gain.clip(-2.5,2.5));a[:,5]=b/(1-s+b)
        result[n]=sorted(a.tolist(),key=lambda r:-r[-1])
    assert i==len(v);return result


def evaluate():
    g=truth();m=read(CACHE/'holdout.json')['images'];report={}
    for tag in ['two400','three53']:
        p=read(BUILD/'fold0'/f'{tag}.json');ids=sorted(p);sizes={n:m[n]['size'] for n in p}
        s=np.load(D/(tag+'.npz'));assert str(s['split'])==sha(SPLIT) and np.array_equal(s['rows'],arr([r for n in ids for r in p[n]]))
        clf,pos,neg=s['values'].T;gap=pos-neg
        modes={'base':np.zeros_like(clf),'local':gap*3,'kernel':clf*.33,'veto':np.minimum(0,clf+.25)*.6,'hybrid':gap*1.5+clf*.18}
        res=report[tag]={}
        for label,z in modes.items():
            q=adjust(p,z);r=map_on(q,g,ids);r['small75']=small_ap75(q,g,sizes);res[label]=r
            fields=('map50_95','map50','map75','small75');by_cls={k:round(100*(x['ap']-res['base']['per_class'][k]['ap']),2) for k,x in r['per_class'].items()}
            print(tag,label,np.round([r[k]-res['base'][k] for k in fields],5),[by_cls.get(i) for i in (4,5,8,9,11)],flush=True)
        dump(D/'eval.json',report)
if __name__=='__main__':evaluate()
