"""One-time locked baseline replay. Reranking code consumes only the frozen cache."""
import pickle
from pathlib import Path
from unittest.mock import patch
import cp20_cp21a as a
import cp20_cp21a_validate as val
import cp20_cp21b as b
from cp20_relstd_cross import overlap
from cp20_area_package import parse, payload
from zipfile import ZipFile

OUT = Path("runs/cp20-qrerank")


def trace(parts, weights, threshold):
    votes = [(i, r, w*r[5]) for i,(rows,w) in enumerate(zip(parts,weights))
             for r in rows if r[5]>0]
    groups = [[] for _ in range(12)]
    for i,r,m in sorted(votes,key=lambda t:-t[2]):
        c=int(r[0])
        best, idx = threshold, None
        for j,(box,total,members) in enumerate(groups[c]):
            if i not in members:
                hit=overlap(r,box)
                if hit>=best:
                    best,idx=hit,j
        if idx is None:
            groups[c].append((r[:5],m,{i:r}))
        else:
            box,total,members=groups[c][idx]
            members[i]=r
            updated=[c,*[(x*total+y*m)/(total+m) for x,y in zip(box[1:],r[1:5])]]
            groups[c][idx]=updated,total+m,members
    rows=[([*box,min(1.,total/sum(weights))],members) for group in groups
          for box,total,members in group]
    return sorted(rows,key=lambda t:-t[0][5])[:100]


def capture(bucket):
    def wrapped(data,names,weights,coords,cut,iou,boost,**kw):
        rows,ends,masks=a_fuse(data,names,weights,coords,cut,iou,boost,**kw)
        src,off=data
        k=len(weights)
        for j,n in enumerate(names):
            parts=[src[off[i]:off[i+1]].tolist() for i in range(j*k,(j+1)*k)]
            entries=trace(parts,weights,iou)
            lo,hi=ends[j:j+2]
            assert [r for r,_ in entries]==rows[lo:hi].tolist(),n
            assert [sum(1<<i for i in ms) for _,ms in entries]==masks[lo:hi].tolist()
            for r,ms in entries:
                if iou==.65:
                    _,x,y,w,h,_=r
                    l,t=max(0,x-w/2),max(0,y-h/2)
                    u,v=min(1,x+w/2),min(1,y+h/2)
                    if u<=l or v<=t:
                        continue
                bucket[n].append((r,ms,k))
        return rows,ends,masks
    return wrapped


a_fuse=a.fuse


def vlm(pool,folds,old):
    raw,info={},{}
    for f in sorted(set(folds.values())):
        ids=sorted(n for n in folds if folds[n]==f)
        bucket={n:[] for n in ids}
        with patch.object(a,'fuse',capture(bucket)):
            p,atoms=pool.predict(ids,f,(1.,1.)) if old else b.predict(pool,ids,f,(1.5,.5))
        raw.update(p)
        for n in ids:
            info[n]=[]
            for (_,ms,k),keys in zip(sorted(bucket[n],key=lambda t:-t[0][5])[:100],atoms[n],strict=True):
                info[n].append((dict(zip(keys,[ms[i] for i in sorted(ms)],strict=True)),k))
    return raw,info


def freeze(tag,raw,info,sizes,three=False,test=False):
    path=OUT/(tag+'.pkl')
    ids=sorted(raw)
    pure=tag in ('44','46')
    if pure:
        p=raw
        meta={n:[(r,None,*item,1) for r,item in zip(raw[n],info[n],strict=True)] for n in ids}
    else:
        cal=b.read_json(a.OUT/'calibration.json')['knots']['s']
        leg=a.aligned(raw,ids,cal['source'],cal['target'])
        tm=b.read_json(a.REG/'teammate'/('test1000.json' if test else 'fold0_val.json')) if three else None
        bucket={n:[] for n in ids}
        with patch.object(val,'fuse',capture(bucket)):
            p,masks=val.cross(leg,tm,a.cp_input(ids,test),ids,val.DET['s'])
        meta={}
        for n in ids:
            lookup={tuple(r):item for r,item in zip(leg[n],info[n],strict=True)}
            meta[n]=[]
            for (_,ms,_),mask in zip(bucket[n],masks[n],strict=True):
                v=ms.get(0)
                det=max((r for i,r in ms.items() if i),key=lambda r:r[5],default=None)
                members,k=lookup[tuple(v)] if v else ({},1)
                meta[n].append((v,det,members,k,mask))
    if test:
        with ZipFile(b.OUT/'packages/3way/pre/results.zip') as z:
            pre=parse(z)
        for n in ids:
            for r,ref in zip(p[n],pre[n],strict=True):
                assert r[0]==ref[0] and float(f'{r[5]:.6f}')==ref[5]
                for i in (1,2):
                    c=max(1,min(999999,round(r[i]*1e6)))
                    assert ref[i]==c/1e6 and ref[i+2]==min(max(1,round(r[i+2]*1e6)),2*min(c,1000000-c))/1e6
        p=pre
    alpha=.2 if pure else .05
    base=b.rerank_area(p,alpha)
    for n in ids:
        order=sorted(range(len(p[n])),key=lambda j:-p[n][j][5]*(min(.25,max(.0001,p[n][j][3]*p[n][j][4]))/.25)**alpha)
        meta[n]=[meta[n][j] for j in order]
        assert [r[:5] for r in base[n]]==[p[n][j][:5] for j in order]
    if test:
        with ZipFile(b.OUT/'packages/3way/results.zip') as z:
            assert all(payload(base[n])==z.read(n+'.txt') for n in ids)
            base=parse(z)
    with path.open('xb') as fp:
        pickle.dump((base,meta,{n:sizes[n] for n in ids}),fp)
    print(tag,len(ids),sum(map(len,base.values())),flush=True)


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    folds,_,sizes,_,_=b.context()
    ids=sorted(folds)
    pool=a.Pool(sizes,b.inputs('val400',ids))
    if not (OUT/'44.pkl').exists():
        raw,info=vlm(pool,folds,True)
        assert raw==b.read_json(a.OUT/'raw.json')
        freeze('44',raw,info,sizes)
    if not (OUT/'46.pkl').exists():
        raw,info=vlm(pool,folds,False)
        with (OUT/'raw.pkl').open('wb') as fp:
            pickle.dump((raw,info),fp)
        freeze('46',raw,info,sizes)
    with (OUT/'raw.pkl').open('rb') as fp:
        raw,info=pickle.load(fp)
    if not (OUT/'400.pkl').exists():
        freeze('400',raw,info,sizes)
    if not (OUT/'77.pkl').exists():
        ids=b.read_json(b.BASE/'ablation-doubleblind.json')['stems']['all_double_blind']
        freeze('77',{n:raw[n] for n in ids},info,sizes,True)
    if not (OUT/'test.pkl').exists():
        sizes=a.context()[2]['Test1000']
        pool=a.Pool(sizes,b.inputs('test1000',sorted(sizes)),True)
        raw,info=vlm(pool,dict.fromkeys(sizes,5),False)
        freeze('test',raw,info,sizes,True,True)
