"""Calibrate per-class ranking and fuse views and detectors on the fixed validation set."""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from compare_vlm import heldout, write_json
from data import CLASS_NAMES, _read_labels
from main import open_dataset
from metrics import evaluate_map
from run_cp2 import flags, run, serving
from submission_zip import package


def fuse(sources, weights, threshold=.55, score_rule="all"):
    if score_rule not in {"all", "present"}:
        raise ValueError("Unknown WBF score rule")
    fused=[]
    for cls in range(len(CLASS_NAMES)):
        active=[(rows,w[cls],k) for k,(rows,w) in enumerate(zip(sources,weights,strict=True)) if w[cls]>0]
        if len(active)==1:
            fused.extend(r for r in active[0][0] if int(r[0])==cls)
            continue
        total=sum(w for _,w,_ in active)
        ranked=sorted(((r,w,k) for rows,w,k in active for r in rows if int(r[0])==cls),
                      key=lambda t:-t[0][5]*t[1])
        clusters=[]
        for row,w,source in ranked:
            xywh=np.asarray(row[1:5])
            best=None
            high=threshold
            for cluster in clusters:
                if source in cluster["sources"]:
                    continue
                ref=cluster["box"]
                lower=np.maximum(xywh[:2]-xywh[2:]/2,ref[:2]-ref[2:]/2)
                upper=np.minimum(xywh[:2]+xywh[2:]/2,ref[:2]+ref[2:]/2)
                area=np.maximum(0,upper-lower).prod()
                iou=area/(xywh[2:].prod()+ref[2:].prod()-area)
                if iou>=high:
                    high,best=iou,cluster
            score=w*row[5]
            if score<=0:
                continue
            if best is None:
                clusters.append(dict(box=xywh,mass=score,sources={source}))
            else:
                best["box"]=(best["box"]*best["mass"]+xywh*score)/(best["mass"]+score)
                best["mass"]+=score
                best["sources"].add(source)
        for cluster in clusters:
            denom = (total if score_rule == "all" else
                     sum(weights[source][cls] for source in cluster["sources"]))
            fused.append([cls, *cluster["box"].tolist(), min(1., cluster["mass"]/denom)])
    result=[]
    for cls,x,y,w,h,score in sorted(fused,key=lambda r:-r[5]):
        left,right=max(0.,x-w/2),min(1.,x+w/2)
        top,bottom=max(0.,y-h/2),min(1.,y+h/2)
        if right>left and bottom>top:
            result.append([cls,(left+right)/2,(top+bottom)/2,right-left,bottom-top,score])
        if len(result)==100:
            break
    return result


def ranked(record,powers,temps):
    result=[]
    for box,coord,ref in zip(record["predictions"],record["ranking_scores"],record.get("reference_scores",[]),strict=True):
        cls=int(box[0])
        score=(coord*(ref if ref is not None else 1.)**powers[cls])**(1/temps[cls])
        result.append([*box[:5],score])
    return result


def each_class(results):
    # The candidates appear in tie-preference order.
    return [max(results,key=lambda pair:pair[1]["per_class"][cls]["ap"])[0] for cls in range(12)]


def make_inputs(args,best,split):
    root=args.output
    alias=best["model"]
    for sub,extra in (("original",[]),("mirror",["--mirror"])):
        out=root/sub
        marker=out/("val-400.json" if split=="val" else "results.zip")
        if marker.exists():
            continue
        out.mkdir(exist_ok=True,parents=True)
        with serving(best["weights"],alias,out/(split+"-server.log")):
            run([args.eval_python,"compare_vlm.py","--model",alias,"--split",split,"--output",out,
                 "--joint",*extra,*flags(best["config"])])
    det=root/f"detector-{split}.json"
    if not det.exists():
        run([args.eval_python,"detector_records.py","--split",split,"--output",det])
    names,_=heldout() if split=="val" else (open_dataset(Path("data/Test1000"),640,labeled=False).names,None)
    modalities=[[json.loads((root/view/split/"samples"/(n+".json")).read_text()) for n in names]
                for view in ("original","mirror")]
    detections=json.loads(det.read_text())
    return names,*modalities,[detections[Path(n).stem] for n in names]


def calibrate(views,det,targets):
    orig,mirror=views
    ones=[1.]*12
    candidate=[]
    for power in [0.,1.,.5,2.,4.]:
        preds=[ranked(r,[power]*12,ones) for r in orig]
        candidate.append((power,evaluate_map(preds,targets)))
    powers=each_class(candidate)
    temps_grid=[]
    for t in [1.,.67,1.5]:
        temps=[t]*12
        preds=[fuse([ranked(a,powers,temps),ranked(b,powers,temps)],[ones,ones])
               for a,b in zip(orig,mirror,strict=True)]
        temps_grid.append((t,evaluate_map(preds,targets)))
    temperatures=each_class(temps_grid)
    tta=[fuse([ranked(a,powers,temperatures),ranked(b,powers,temperatures)],[ones,ones])
         for a,b in zip(orig,mirror,strict=True)]
    mixes=[]
    for detector_gain in [1.,.5,2.,.25,4.,0.,-1.]:
        # -1 selects the supervised detector alone for the class.
        vlm_w=[float(detector_gain>=0)]*12
        det_w=[detector_gain if detector_gain>=0 else 1.]*12
        preds=[fuse([v,d],[vlm_w,det_w]) for v,d in zip(tta,det,strict=True)]
        mixes.append((detector_gain,evaluate_map(preds,targets)))
    ref_values=[s for r in orig for s in r.get("reference_scores",[]) if s is not None]
    return dict(powers=powers,temperatures=temperatures,detector_gain=each_class(mixes),
                coordinate_only=candidate[0][1],uncalibrated_product=candidate[1][1],
                reference_coverage=len(ref_values)/max(1,sum(len(r["predictions"]) for r in orig)),
                reference_count=len(ref_values),reference_below_099=sum(v<.99 for v in ref_values),
                reference_quantiles=np.quantile(ref_values,[0,.25,.5,.75,1]).tolist() if ref_values else [])



def apply(a,b,d,config):
    powers,temps,gain=(config[k] for k in ("powers","temperatures","detector_gain"))
    orig=ranked(a,powers,temps)
    tta=fuse([orig,ranked(b,powers,temps)],[[1.]*12,[1.]*12])
    fused=fuse([tta,d],[[float(w>=0) for w in gain],[w if w>=0 else 1. for w in gain]])
    return orig,tta,fused


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--output",type=Path,default=Path("runs/cp5"))
    cli.add_argument("--eval-python",default=str(Path.home()/"kaggle/.venv/bin/python"))
    args=cli.parse_args()
    choices=[json.loads(Path(f"runs/{cp}/ablation.json").read_text())["best"] for cp in ("cp2","cp3")]
    choices.append(json.loads(Path("runs/cp4/best.json").read_text()))
    best=max(choices,key=lambda r:r["metrics"]["map50_95"])
    names,orig,mirror,det=make_inputs(args,best,"val")
    _,data=heldout()
    targets=[_read_labels(data[n][3]) for n in names]
    config=calibrate((orig,mirror),det,targets)
    write_json(args.output/"calibration.json",config)
    predictions=[]
    timing={}
    detector_seconds=json.loads((args.output/"detector-val.timing.json").read_text())
    for a,b,d in zip(orig,mirror,det,strict=True):
        started=time.monotonic()
        predictions.append(apply(a,b,d,config))
        timing[a["name"]]=a["seconds"]+b["seconds"]+detector_seconds[Path(a["name"]).stem]+time.monotonic()-started
    report=dict(model=best["model"],count=400,metrics=evaluate_map([p[2] for p in predictions],targets),
                single=evaluate_map([p[0] for p in predictions],targets),
                tta=evaluate_map([p[1] for p in predictions],targets),
                supervised=evaluate_map(det,targets),calibration=config,
                parse_errors=sum(bool(r["parse_error"]) for r in orig+mirror),
                token_limit_replies=sum(r["finish_reason"]=="length" for r in orig+mirror),
                seconds_by_image=timing, timing_scope="two VLM request times, amortized detector batch and fusion")
    write_json(args.output/"val-400.json",report)
    names,orig,mirror,det=make_inputs(args,best,"test")
    records=[]
    for name,a,b,d in zip(names,orig,mirror,det,strict=True):
        pred=apply(a,b,d,config)[2]
        records.append(dict(name=name,predictions=pred,ranking_scores=[r[5] for r in pred],
                            parse_error=a["parse_error"] or b["parse_error"]))
    package(names,records,args.output/"results.zip")


if __name__=="__main__":
    main()
