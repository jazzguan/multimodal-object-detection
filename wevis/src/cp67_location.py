"""CP67 localization: split by scene, measure incremental value over a matched control."""
import argparse
from cp57_edges import np,robust_fit,relocate,encode
from cp45_panels import read,truth,BUILD,H2,WV,DEST,dump,arr,CACHE
from cp55_route import transfer
from cp65_audit import summarize,difference
from cp67_audit import RUN,KEYS


def features(base,src,meta,g=None):
    items={}
    for n,rows in sorted(base.items()):
        a=arr(rows)
        if not len(a):continue
        s=[meta[n]['width'],meta[n]['height']]
        # Placeholders keep the input contract; no previous refiner prediction is used.
        neutral=np.zeros((len(a),9));neutral[:,4:8]=.05
        items[n]=encode(rows,[q[n] for q in src],neutral,s,None if g is None else g[n])
    return items


def fit(tr,meta,held):
    scenes={meta[n]['scene_group'] for n in held}
    keys=[n for n in tr if meta[n]['scene_group'] not in scenes]
    assert not set(keys)&set(held) and len(keys)>200
    return robust_fit(*(np.concatenate([tr[n][j] for n in keys]) for j in range(3)))


def predict(base,items,coef):
    out={}
    for n,r in base.items():
        if not r:out[n]=[];continue
        x,_,_,unit=items[n]
        out[n]=relocate(r,(x@coef).reshape(-1,4)*unit)
        a,b=arr(r),arr(out[n]);assert np.array_equal(a[:,[0,5]],b[:,[0,5]])
    return out


def run(e):
    g=truth();meta=read(WV/'fold0/images.json');sizes={n:r['size'] for n,r in read(CACHE/'holdout.json')['images'].items()}
    src=[read(WV/'fold0'/f) for f in ['vlm_cp21b_cp9_val400.json','cp18a_val400_xc.json']]+[read(H2/'cp37-e19-tiles.json')]
    extra={k:read(RUN/f'{k}-e{e}.json') for k in KEYS}
    assert all(set(p)==set(g) for p in [*src,*extra.values()])
    panels={t:transfer(read(BUILD/'fold0'/f'{t}.json'),read(DEST/f'cp37-{t}.json')) for t in ('two400','three53')}
    full,strict=panels.values()
    assert set(strict)<set(full)
    out={t:{'base':summarize(p,g,sizes)} for t,p in panels.items()}
    for key,ks in [('control',[]),('rgb',['rgb']),('sensors',['ir','depth']),('tri',['tri']),('all',KEYS)]:
        refs=src+[extra[k] for k in ks]
        tr=features(full,refs,meta,g);other=features(strict,refs,meta);oof={}
        for fold in range(5):
            held={n:r for n,r in full.items() if meta[n]['inner_fold']==fold}
            oof.update(predict(held,tr,fit(tr,meta,held)))
        assert set(oof)==set(full)
        q=predict(strict,other,fit(tr,meta,strict))
        for tag,p in [('two400',oof),('three53',q)]:
            group=out[tag];row=summarize(p,g,sizes);delta=difference(row,group['base'])
            change=difference(row,group['control']['result']) if key!='control' else None
            group[key]=dict(result=row,delta=delta,increment=change)
            dump(RUN/f'location-{e}-{tag}-{key}.json',p)
            print(tag,key,'AP %.6f vs CP55 %+.6f common %+.6f'%(row['ap'],delta['ap'],delta['common']),delta['hits'],
                  'vs ctrl',None if change is None else round(change['ap'],6),flush=True)
    dump(RUN/f'location{e}.json',out)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--epoch',type=int,required=True);run(p.parse_args().epoch)
