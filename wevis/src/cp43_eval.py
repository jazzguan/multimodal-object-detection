from cp43_fuse import *
from cp22_data import BUILD,dump,ROOT
from cp32_eval import cover
from pool_metrics import map_on
from fuse_teammate import read_gt
import json
D=BUILD/'cp43'

def run():
    q=json.loads((D/'val.json').read_text());assert len(q)==400;raw={n:pool(v) for n,v in q.items()};dump(D/'pred.json',raw)
    for tag in ['two400','three53']:
        base=json.loads((BUILD/'fold0'/(tag+'.json')).read_text());ids=sorted(base)
        gt={n:read_gt(ROOT/'data/Train2000/labels'/(n+'.txt')).astype('f').astype(float) for n in ids};old=cover(base,gt);z=cover(raw,gt)
        print(tag,len(old),'extra',[(int(((old<t)&(z>=t)).sum()),int(((old>=t)&(z>=t)).sum())) for t in [.5,.75,.9]])
        m=map_on(base,gt,ids);res=dict(old=m)
        for k,params in [('loc',dict(rank=0,add=0)),('score',dict(move=0,add=0)),('add',dict(move=0,rank=0)),('all',{}),('fixed',dict(classes=[4,6,8]))]:
            p={n:merge(base[n],raw[n],**params) for n in ids};a=map_on(p,gt,ids);res[k]=a
            print(k,round(a['map50_95'],6),*[round(a[u]-m[u],6) for u in ['map50_95','map50','map75']],{c:round(v['ap']-m['per_class'][c]['ap'],4) for c,v in a['per_class'].items() if abs(v['ap']-m['per_class'][c]['ap'])>.00001})
        dump(D/(tag+'.json'),res)
if __name__=='__main__':run()
