"""Hold out all strict TM scenes for transfer, group-cross-validate other images."""
from cp58_score import np,design,train,predict,combine
from cp57_stress import describe,read,truth,BUILD,H2,WV,D,dump
import argparse
OUT=BUILD/'cp58'

def assemble(tag,src,meta,g):
    p=read(BUILD/'fold0'/f'{tag}.json');e=read(BUILD/'cp26-e18'/f'{tag}-scaled26-v1-ema18.offsets.json')['offsets']
    data={n:design(a,[s[n] for s in src],e[n],[meta[n]['width'],meta[n]['height']],g[n] if tag=='two400' else None) for n,a in p.items() if a}
    return p,data


def cross(tr,test,meta,strict):
    out={}
    for f in ([None] if strict else range(5)):
        held={n for n in test if f is None or meta[n]['inner_fold']==f}
        scenes={meta[n]['scene_group'] for n in held}
        fit=[v for n,v in tr.items() if meta[n]['scene_group'] not in scenes]
        assert len(fit)+len(held)<=400
        model=train(*(np.vstack(v) for v in zip(*fit)))
        for n in held:out[n]=predict(test[n] if strict else test[n][0],model)
    return out


def run(ep,extra=None):
    g=truth();meta=read(WV/'fold0/images.json');src=[read(WV/'fold0'/n) for n in ['vlm_cp21b_cp9_val400.json','cp18a_val400_xc.json']]
    if ep:src.append(read(H2/f'cp37-e{ep}-tiles.json'))
    if extra:src.append(read(extra))
    name=f'h{ep}'+('-extra' if extra else '');assert all(set(s)==set(g) for s in src)
    p,tr=assemble('two400',src,meta,g);out={}
    for tag,record in [('two400',(p,tr)),('three53',assemble('three53',src,meta,g))]:
        base,x=record;probs=cross(tr,x,meta,tag=='three53');result={};out[tag]=result
        refined=None
        if ep:refined=read(D/('h'+str(ep)+('-two400.json' if tag=='two400' else '-strict53.json')))
        for method,prior in [('rerank',base),('joint',refined)]:
            if not prior:continue
            assert all([a[-1] for a in base[n]]==[a[-1] for a in prior[n]] for n in base)
            q={n:combine(rows,probs[n]) if rows else [] for n,rows in prior.items()}
            print(name,tag,method,flush=True);result[method]=describe(base,q,g)
            dump(OUT/f'{name}-{tag}-{method}.json',q)
        dump(OUT/f'{name}-summary.json',out)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--h2',type=int,default=19);ap.add_argument('--extra');a=ap.parse_args();run(a.h2,a.extra)
