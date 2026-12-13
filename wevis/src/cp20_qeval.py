"""Evaluate locked OOF scores and scene-disjoint transfer with paired bootstrap."""
from cp20_qrerank import (OUT,BASE,Data,MODELS,context,fit,read_json,Path,np,pickle,json,ProcessPoolExecutor)
from cp20_cp21b_report import measure,interval
from pool_metrics import map_on

FIELDS='map50_95 map75 small_ap75 sign_ap75 light_ap noTri noC7'.split()


def groups():
    folds,scenes,_,_,clean=context()
    splits=read_json(BASE/'ablation-doubleblind.json')['stems']
    mapping={Path(r['name']).stem:r['scene_group'] for r in read_json('../splits/groups.json')['images']}
    train=Path('../../work/splits/train.txt')
    ids={Path(line).stem for line in train.read_text().splitlines()}
    assert len(ids)==1600
    banned={mapping[n] for n in ids}
    sets={'77':sorted(splits['all_double_blind']),'29':sorted(splits['unleaked_double_blind'])}
    for src,dest in [('77','53'),('29','25')]:
        sets[dest]=[n for n in sets[src] if scenes[n] not in banned]
        assert len(sets[dest])==int(dest) and len({scenes[n] for n in sets[dest]})==int(dest)-1
    assert not {scenes[n] for n in sets['77']}&{scenes[n] for n in clean}
    return sets


def transfer(tag):
    _,_,_,gt,clean=context()
    data=Data('400',gt)
    other=Data(tag)
    lock=read_json(OUT/'400-lock.json')['choices']
    hold=tag=='77'
    t=np.array([not hold or n in clean for n in data.names for _ in data.p[n]])
    out={}
    for m,(_,alpha,lam) in lock['clean' if hold else 'lock'].items():
        d,_=fit(data,t,other,np.ones(len(other.s),bool),m,alpha)
        scores=other.score(d,lam)
        out[m]=other.rows(scores)
        if tag=='test':
            out[m]=(out[m],{n:np.argsort(-scores[other.slices[n]],kind='stable').tolist() for n in other.names})
    return out


def evaluate(job):
    tag,model=job
    folds,scenes,sizes,gt,_=context()
    cv=tag in ('400','44','46')
    if model=='base':
        with (OUT/((tag if cv else '77')+'.pkl')).open('rb') as file:
            p=pickle.load(file)[0]
    else:
        with (OUT/((tag if cv else '77')+'-oof.pkl')).open('rb') as file:
            p=pickle.load(file)[model]
    if not cv:
        p={n:p[n] for n in read_json(OUT/'sets.json')[tag]}
    m,draws=measure(p,gt,sizes,scenes)
    metrics={k:m[k] for k in FIELDS}
    if tag in ('53','25'):
        assert m['per_class'][7] is None
    if model=='base':
        if tag in ('53','25'):
            assert round(m['map50_95']*100,3)=={'53':58.618,'25':59.662}[tag]
        else:
            ref=read_json('runs/cp21b-oracle-audit/report.json')['weights']['old' if tag=='44' else '0.5']
            expected=ref['vlm' if tag in ('44','46') else tag]
            actual=[m[k]*100 for k in ('map50','map75','map50_95','small_ap75')]
            assert actual==expected,(tag,actual,expected)
    fold_ap=[map_on(p,gt,[n for n in sorted(p) if folds[n]==i])['map50_95'] for i in range(5)] if cv else []
    print(tag,model,m['map50_95'],flush=True)
    return dict(metrics=metrics,folds=fold_ap,scenes=len({scenes[n] for n in p}),images=len(p),
                draws={k:draws[k] for k in ('map50_95','noTri','noC7')})


if __name__=='__main__':
    sets=groups()
    (OUT/'sets.json').write_text(json.dumps(sets,indent=2))
    with (OUT/'77-oof.pkl').open('wb') as file:
        pickle.dump(transfer('77'),file)
    tags=['400','46','44',*sets]
    jobs=[(tag,m) for tag in tags for m in ('base',*MODELS)]
    with ProcessPoolExecutor(6) as pool:
        results=dict(zip(jobs,pool.map(evaluate,jobs)))
    report={}
    for tag in tags:
        report[tag]={}
        base=results[tag,'base']
        for m in ('base',*MODELS):
            item=results[tag,m]
            item['delta']={k:None if v is None else v-base['metrics'][k] for k,v in item['metrics'].items()}
            item['fold_delta']=(np.array(item['folds'])-base['folds']).tolist()
            item['ci']={k:interval(v-base['draws'][k]) for k,v in item['draws'].items()}
            item['absolute_ci']={k:interval(v) for k,v in item['draws'].items()}
            report[tag][m]={k:v for k,v in item.items() if k!='draws'}
    (OUT/'metrics.json').write_text(json.dumps(report,allow_nan=False,indent=2))
