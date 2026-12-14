"""CP63 closing diagnostic: independent agreement on objects absent from CP55.
No movement or reranking of prior detections. Only Train2000 validation files.
"""
from cp45_panels import read, BUILD, DEST, arr, truth, iou, dump, np
from cp55_route import transfer
from cp51_eval import cover
from pool_metrics import map_on
from metrics import _match

ROOT=BUILD/'cp63-pair-f0-v1'


def supplement(prior,conv,swin):
    if len(prior)>=100 or not conv or not swin:return prior
    p=arr(prior);a=arr(conv);b=arr(swin)
    # A candidate must be supported by both branches at the same location.
    ov=iou(a,b)*(a[:,None,0]==b[None,:,0]);pairs=np.argwhere(ov>=.60)
    if not len(pairs):return prior
    extra=[];left=set();right=set()
    u,v=pairs.T;weights=np.sqrt(a[u,5]*b[v,5])*ov[u,v]
    for k in np.argsort(-weights,kind='stable'):
        j,h=pairs[k]
        if j in left or h in right or min(a[j,5],b[h,5])<.05:continue
        left.add(j);right.add(h)
        coord=(a[j,1:5]*a[j,5]+b[h,1:5]*b[h,5])/(a[j,5]+b[h,5])
        row=[int(a[j,0]),*coord,float(.15*weights[k])]
        past=arr(prior+extra);s=iou(arr([row]),past)[0]
        if np.any((s>.42)&(past[:,0]==row[0])) or np.any((s>.60)&(past[:,5]>.1)):continue
        extra.append(row)
        if len(extra)+len(prior)>=100:break
    return sorted(prior+extra,key=lambda r:-r[5])


def matches(p,g):
    total=np.zeros(10,dtype=int)
    for n,r in p.items():
        x=arr(r);y=g[n]
        for c in np.unique(y[:,0]):total+=_match(x[x[:,0]==c],y[y[:,0]==c]).sum(0)
    return total[[0,5,8,9]]


def run():
    g=truth();history=[read(f) for f in sorted(ROOT.glob('metrics*.json'))]
    epochs={k:max(history,key=lambda r:r['results'][k]['map50_95'])['epoch'] for k in ('conv','swin')}
    a,b=[read(ROOT/f'{k}-e{ep}.json') for k,ep in epochs.items()];assert set(a)==set(b)==set(g)
    report=dict(epochs=epochs)
    for tag in ('two400','three53'):
        base=transfer(read(BUILD/'fold0'/f'{tag}.json'),read(DEST/f'cp37-{tag}.json'))
        ids=sorted(base);q={n:supplement(base[n],a[n],b[n]) for n in ids}
        assert all(len(q[n])<=100 and all(row in q[n] for row in base[n]) for n in ids)
        m=map_on(q,g,ids);r=map_on(base,g,ids);common=(0,2,3,4,5,6,8,9)
        s=dict(added=sum(len(q[n])-len(base[n]) for n in ids),ap=m['map50_95'],base=r['map50_95'],
               delta=m['map50_95']-r['map50_95'],common=float(np.mean([m['per_class'][c]['ap']-r['per_class'][c]['ap'] for c in common])),
               net=(matches(q,g)-matches(base,g)).tolist())
        report[tag]=s;print(tag,s)
        for top in (100,10):
            miss=~cover(base,g);x,y=[cover({n:p[n][:top] for n in ids},g)&miss for p in [a,b]]
            s[f'top{top}']=[v.sum(0).tolist() for v in [x&~y,x&y,y&~x,x|y]]
    dump(ROOT/'consensus.json',report)

if __name__=='__main__':run()
