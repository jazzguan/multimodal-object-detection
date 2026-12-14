"""Direct transfer tests: TM as a strict group holdout; also test different detector strengths."""
from cp57_eval import np,read,truth,BUILD,H2,WV,D,dump,features,robust_fit,relocate,metrics
from metrics import _match

def fit_apply(tr,p,items,meta):
    held={meta[n]['scene_group'] for n in p}
    fit=[v for n,v in tr.items() if meta[n]['scene_group'] not in held]
    beta=robust_fit(*(np.concatenate(c) for c in list(zip(*fit))[:3]))
    q={n:relocate(p[n],(x@beta).reshape(-1,4)*unit) for n,(x,_,_,unit) in items.items()}
    return q,len(fit)

def describe(p,q,g):
    assert set(p)==set(q)
    def hits(rows):
        z=np.zeros((12,10),int)
        for n,boxes in rows.items():
            a=np.array(boxes).reshape(-1,6);t=g[n]
            for c in np.unique(t[:,0]).astype(int):z[c]+=_match(a[a[:,0]==c],t[t[:,0]==c]).sum(0)
        return z
    h=hits(q)-hits(p);m=metrics(q,g,list(p));r=metrics(p,g,list(p))
    d={k:m[k]-r[k] for k in ('ap','ap50','ap75','weighted','common')}
    print('n',len(p),'AP',round(m['ap'],6),'delta',np.round(list(d.values()),6),'hits@50/75/90/95',h.sum(0)[[0,5,8,9]],flush=True)
    return dict(metrics=m,delta=d,hit_delta=h.tolist(),before=r)


def run():
    g=truth();meta=read(WV/'fold0/images.json');sources=[read(WV/'fold0'/n) for n in ['vlm_cp21b_cp9_val400.json','cp18a_val400_xc.json']]
    result={}
    for ep in (10,19):
        src=sources+[read(H2/f'cp37-e{ep}-tiles.json')];raw,tr=features('two400',src,g,meta);p,items=features('three53',src,g,meta)
        q,h=fit_apply(tr,p,items,meta);print('H2',ep,'fit',h,flush=True);assert h<348
        result[ep]={'fit':h,'strict53':describe(p,q,g)};dump(D/f'h{ep}-strict53.json',q)
        same={n:raw[n] for n in p};alt,_=fit_apply(tr,same,{n:tr[n] for n in p},meta)
        result[ep]['withoutTM53']=describe(same,alt,g)
        result[ep]['oof400']=describe(raw,read(D/f'h{ep}-two400.json'),g)
        dump(D/'stress.json',result)
if __name__=='__main__':run()
