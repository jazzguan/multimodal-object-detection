"""Grouped box regression. Hold out all scenes from the 53 image comparison together."""
from cp57_edges import robust_fit
from cp69 import np,boxes,encode,relocate
from cp45_panels import read,truth,BUILD,DEST,H2,WV,evaluate
from cp22_data import dump
from cp55_route import transfer

OUT=BUILD/'cp69'


def run():
    gt=truth()
    meta=read(WV/'fold0/images.json')
    src=read(H2/'cp37-e10-tiles.json')
    two=read(BUILD/'fold0/two400.json')
    three=read(BUILD/'fold0/three53.json')
    banks={'two':two,'three':three,
           'cp55_400':transfer(two,read(DEST/'cp37-two400.json')),
           'cp55_53':transfer(three,read(DEST/'cp37-three53.json')),
           'vlm':read(WV/'fold0/vlm_cp21b_area_val400.json')}
    def enc(n,v,fit):
        return encode(boxes(v),[meta[n]['width'],meta[n]['height']],src[n],gt[n] if fit else None)
    train={n:enc(n,v,True) for n,v in two.items() if v}
    def fit(held):
        scene={meta[n]['scene_group'] for n in held}
        ids=sorted(n for n in train if meta[n]['scene_group'] not in scene)
        return robust_fit(*(np.concatenate(r,axis=0) for r in zip(*(train[n] for n in ids))),penalty=90.)
    models=[fit([n for n in two if meta[n]['inner_fold']==i]) for i in range(5)]
    strict=fit(three)
    dump(OUT/'model.json',fit([]).tolist())
    report={}
    for tag,bank in banks.items():
        ref=evaluate(bank,gt)
        report[tag]={'base':ref}
        data={n:enc(n,v,False) for n,v in bank.items() if v}
        for fraction in [.65,1.]:
            q={n:relocate(boxes(v),data[n],strict if len(bank)==53 else models[meta[n]['inner_fold']],fraction) if v else [] for n,v in bank.items()}
            m=evaluate(q,gt)
            report[tag][str(fraction)]=m
            print(tag,fraction,round(m['primary'],6),*[round(m[k]-ref[k],5) for k in ('primary','alternative','ap50','ap75','ap90')],flush=True)
            dump(OUT/f'{tag}-{fraction}.json',q)
        dump(OUT/'scores.json',report)


if __name__=='__main__':
    run()
