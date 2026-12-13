"""Test-blind recipes and read-back audits for VLM-leg candidates."""
import argparse
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED, ZipInfo

import numpy as np

from archive_checkpoint import verify_test_zip
from cp20_area_package import leaders, parse
from cp20_cp18a_3fold import quantize_and_package, run_hard_gates
from cp20_relstd_cross import RARE, overlap
from cp20_vlmleg_area import (A, B, BASE, OUT, REG, calibrated, context, cp_input, key,
                               merge, raw_vlm, read_json, save, scaled)
from run_cp20_cross import DATA

ARCHIVE = Path("../resultszip")
CONTROL = ARCHIVE/"feat-cp20-final-ensemble-22f5cf6/cp20i/results.zip"
PURE = ARCHIVE/"feat-cp20-final-ensemble-92be08b/cp20f/results.zip"


def source_ranks(before, after, masks, names, raw):
    tables = {}
    for cls,label in RARE.items():
        control = leaders(before,cls)
        used=set()
        rows=[]
        for rank,(stem,i,r) in enumerate(leaders(after,cls),1):
            hits=[(overlap(row,r),j) for j,(n,_,row) in enumerate(control,1)
                  if n==stem and j not in used]
            iou,j=max(hits,default=(0.,0))
            if iou>=.7:
                used.add(j)
            else:
                j=None
            sources=[s for bit,s in enumerate(names) if masks[stem][i] & (1<<bit)]
            evidence={s:max((b[5] for b in p[stem] if b[0]==cls and overlap(b,r)>=.5),default=0.)
                      for s,p in raw.items()}
            protected=rank<=12 if cls==11 else True
            entered=j is None or (cls==11 and rank<=12 and j>12)
            rows.append(dict(rank=rank,stem=stem,xywh=r[1:5],score=r[5],area=r[3]*r[4],
                             source=sources,raw_support=evidence,previous_rank=j,
                             entered=entered,protected=protected,vlm_only_entry=entered and sources==["vlm"],
                             unsupported_single=entered and len(sources)==1 and
                             evidence["vlm"]<.01 and evidence.get("tm",0.)<.10))
        tables[label]=rows
    return tables


def audit(track,source,pt):
    folder=(OUT/f"{track}-{source}-{key(pt)}").resolve()
    sizes=context()[2]["Test1000"]
    ids=sorted(sizes)
    cp=cp_input(ids,True)
    tm=read_json(REG/"teammate/test1000.json") if track=="A" else None
    vlm=calibrated(source,ids,True)
    leg,clip=scaled(vlm,pt)
    raw=raw_vlm(source,True)
    reference=read_json(BASE/"results-summary.json")["audit_vs_cp14b"]["candidate"]
    if track=="B":
        from import_module import stats
        with ZipFile(PURE) as z:
            reference=stats(parse(z),sizes)
    total=np.zeros(3 if tm else 2)
    pred,masks=merge(leg,tm,cp,ids,mass_totals=total)
    report,rows=quantize_and_package(folder,pred,sizes,reference)
    path=folder/"results.zip"
    # Deterministic ZIP metadata; retain exact historical prediction serialization.
    with ZipFile(path) as z:
        files=[(n,z.read(n)) for n in sorted(z.namelist())]
    with ZipFile(path,"w") as z:
        for n,data in files:
            z.writestr(ZipInfo(n),data,compress_type=ZIP_DEFLATED,compresslevel=9)
    verify_test_zip(path,DATA/"Test1000/visible")
    report.update(zip_bytes=path.stat().st_size,zip_sha256=sha256(path.read_bytes()).hexdigest(),
                  zip_mib=path.stat().st_size/2**20)
    save(folder/"test-audit.json",report)
    empty={n:[] for n in ids}
    hard=run_hard_gates(str(folder),rows,raw,leg,tm or empty,cp,report,w_tm=1. if tm else 0.)
    with ZipFile(CONTROL if tm else PURE) as z:
        before=parse(z)
    evidence={"vlm":raw,"cp18a":cp}
    if tm:
        evidence["tm"]=tm
    names=("vlm","tm","cp18a") if tm else ("vlm","cp18a")
    for n in ids:
        kept=[mask for r,mask in zip(pred[n],masks[n],strict=True) if round(r[5],6)>0]
        assert len(kept)==len(rows[n])
        masks[n]=kept
    rare=source_ranks(before,rows,masks,names,evidence)
    audit=dict(track=track,source=source,point=pt,clipping=clip,quantiles=report["stats"]["test1000_quantiles"],
               hard=hard,vlm_mass_fraction=total[0]/total.sum(),rare=rare,
               bytes=report["zip_bytes"],sha256=report["zip_sha256"])
    save(folder/"audit.json",audit)
    return audit


def clipping_grid():
    folds,_,sizes,_=context()
    report={}
    for split,ids in (("fold0",folds),("test1000",sizes["Test1000"])):
        for source,grid in (("36",B),("39",A+B)):
            v=calibrated(source,sorted(ids),split=="test1000")
            report[f"{split}-{source}"]={key(p):scaled(v,p)[1] for p in sorted(set(grid))}
    save(OUT/"clipping.json",report)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("track",choices=["A","B","clipping"])
    parser.add_argument("source",nargs="?")
    parser.add_argument("point",nargs="*",type=float)
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.track=="clipping":
        clipping_grid()
    else:
        audit(args.track,args.source,tuple(args.point))
