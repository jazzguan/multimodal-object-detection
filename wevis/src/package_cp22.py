"""Apply an assessed, locked CP22 or CP23 configuration to the exact #47 release."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
from cp22_data import BUILD, WV, ROOT, dump, sha
from cp22_predict import raw_outputs,correct
from cp20_area_package import parse, payload
from cp20_cp18a_3fold import quantize_rows


def load_decision(a):
    report=json.loads(a.report.read_text())
    if 'models' in report:
        key=a.refiner.parent.name+'-'+a.refiner.stem
        item=report['models'][key]
        if item['checkpoint_sha256']!=sha(a.refiner) or a.verifier:raise ValueError('Mismatched CP22 checkpoint')
        rows=[item['measurements'][tag][a.variant] for tag in ('two400','three53')]
        config=rows[0]['config']
        if config!=rows[1]['config']: raise ValueError('Inconsistent settings')
        params=config.copy()
        sem=None
    else:
        if report['refiner']!=sha(a.refiner) or not a.verifier or report['verifier']!=sha(a.verifier):
            raise ValueError('Mismatched CP23 checkpoint')
        rows=[report['groups'][tag]['compare'][a.variant] for tag in ('two400','three53')]
        config=rows[0]['params']
        if config!=rows[1]['params']:raise ValueError('Inconsistent settings')
        params={k:config[k] for k in ['blend','adaptive']}
        sem={k:config[k] for k in ['strength','localization']}
    primary,secondary=[r['delta'] for r in rows]
    if primary['map50_95']<.002 or primary['small_ap75']<=0 or secondary['map50_95']<=0 or sum(d>0 for d in primary['folds'])<3:
        raise ValueError('Validation evidence insufficient for packaging')
    return params,sem,rows


def emit(pred,destination,original):
    from collections import Counter
    from math import isfinite
    temp=destination.with_suffix('.tmp')
    if destination.exists(): raise FileExistsError(destination)
    if len(pred)!=1000 or pred.keys()!=original.keys():raise ValueError('Image set changed')
    with ZipFile(temp,'w') as f:
        for n,rows in sorted(quantize_rows(pred).items()):
            f.writestr(ZipInfo(n+'.txt'),payload(rows),compress_type=ZIP_DEFLATED,compresslevel=9)
    with ZipFile(temp) as f:
        assert len(f.namelist())==1000 and f.testzip() is None
        got=parse(f)
        for n,rows in got.items():
            if len(rows)>100 or Counter(r[0] for r in rows)!=Counter(r[0] for r in original[n]):raise ValueError(n)
            for r in rows:
                c,x,y,w,h,p=r
                if not (all(isfinite(v) for v in r) and c in range(12) and 0<p<=1 and min(w,h)>0 and min(x-w/2,y-h/2)>=-1e-9 and max(x+w/2,y+h/2)<=1+1e-9):raise ValueError((n,r))
    temp.replace(destination)


def package(a):
    params,sem,measurements=load_decision(a)
    base=WV/'build/47/results.zip'
    record=json.loads((WV/'release/recipe.json').read_text())['outputs']['47']
    with ZipFile(base) as f:
        import hashlib
        digest=hashlib.sha256()
        for n in sorted(f.namelist()):digest.update(n.encode()+b'\0'+f.read(n)+b'\0')
        if digest.hexdigest()!=record['txt_sha256']:raise ValueError('Replay #47 first')
        original=parse(f)
    folder=BUILD/a.name
    folder.mkdir(parents=True,exist_ok=False)
    decision=dict(input_sha=sha(base),validation=measurements,report_sha=sha(a.report),refiner=sha(a.refiner),
                  verifier=sha(a.verifier) if a.verifier else None,params=params,semantic=sem,variant=a.variant)
    dump(folder/'decision.json',decision)
    p=correct(original,raw_outputs(original,a.refiner,test=True),**params)
    if sem:
        from cp23_predict import verify_rows,adjust
        p=adjust(p,verify_rows(original,a.verifier,test=True),**sem)
    dest=folder/'results.zip'
    emit(p,dest,original)
    decision.update(result_sha=sha(dest),bytes=dest.stat().st_size,images=len(p),boxes=sum(map(len,p.values())))
    dump(folder/'manifest.json',decision)
    print(dest,decision['result_sha'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report',type=Path,required=True)
    p.add_argument('--refiner',type=Path,required=True)
    p.add_argument('--verifier',type=Path)
    p.add_argument('--variant',required=True)
    p.add_argument('--name',required=True)
    package(p.parse_args())
