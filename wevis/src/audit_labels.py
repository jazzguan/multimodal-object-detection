"""Flag potential errors in the 1600 training annotations using cross-model agreement."""
import argparse
import json
from pathlib import Path

import numpy as np

from compare_vlm import heldout, write_json
from data import _read_labels
from metrics import _corners


def overlaps(row, others):
    if not len(others):
        return np.zeros(0)
    a=_corners(np.asarray([row]))[0]
    b=_corners(others)
    area=np.maximum(0,np.minimum(a[2:],b[:,2:])-np.maximum(a[:2],b[:,:2])).prod(axis=1)
    union=(a[2:]-a[:2]).prod()+(b[:,2:]-b[:,:2]).prod(axis=1)-area
    return np.divide(area,union,out=np.zeros_like(area),where=union>0)


def evidence(models, truth):
    issues=[]
    consensus=[]
    for i, rows in enumerate(models):
        for box in rows:
            supporters=[box]
            for other in models[i+1:]:
                candidates=other[other[:,0]==box[0]]
                score=overlaps(box,candidates)
                if score.size and score.max()>=0.55:
                    supporters.append(candidates[score.argmax()])
            if len(supporters)<2:
                continue
            candidate=np.mean(supporters,axis=0)
            candidate[0]=box[0]
            if any(old[0]==box[0] and overlaps(candidate,np.array([old]))[0]>=0.5 for old in consensus):
                continue
            consensus.append(candidate)
            same=truth[truth[:,0]==box[0]]
            agreement=overlaps(candidate,same).max(initial=0)
            if agreement>=0.5:
                continue
            wrong_class=overlaps(candidate,truth[truth[:,0]!=box[0]]).max(initial=0)
            reason="class" if wrong_class>=0.55 else ("offset" if agreement>=0.2 else "missing")
            issues.append(dict(kind=reason, support=len(supporters), box=candidate[:5].tolist(),
                               same_class_iou=float(agreement)))
    return issues


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--vlm",type=Path,nargs="+",required=True,help="Distinct training-prediction sample folders")
    cli.add_argument("--detector",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    args=cli.parse_args()
    val,data=heldout()
    names=sorted(set(data)-set(val))
    detector=json.loads(args.detector.read_text())
    if len(names)!=1600 or len(detector)!=1600 or len(set(args.vlm))!=len(args.vlm):
        raise ValueError("Invalid training audit inputs")
    # Coordinate-token probabilities rank boxes within a model. Their scales
    # shift after SFT, so derive each cutoff solely from its Train1600 outputs.
    cutoffs=[]
    for base in args.vlm:
        scores=[s for name in names for s in json.loads((base/(name+".json")).read_text())["ranking_scores"]]
        if not scores:
            raise ValueError(f"No ranked training proposals in {base}")
        cutoffs.append(float(np.quantile(scores,0.25)))
    write_json(args.output.with_suffix(".thresholds.json"),
               dict(training_images=len(names),vlm_lower_quartile=dict(zip(map(str,args.vlm),cutoffs))))
    reports={}
    for name in names:
        models=[]
        for base,cutoff in zip(args.vlm,cutoffs,strict=True):
            r=json.loads((base/(name+".json")).read_text())
            if r["name"]!=name or r["parse_error"]:
                raise ValueError(f"Invalid prediction for {name}")
            rows=[b[:5]+[s] for b,s in zip(r["predictions"],r["ranking_scores"],strict=True) if s>=cutoff]
            models.append(np.asarray(rows).reshape(-1,6))
        raw=np.asarray(detector[Path(name).stem]).reshape(-1,6)
        models.append(raw[raw[:,5]>=0.2])
        truth=_read_labels(data[name][3]).numpy()
        issues=evidence(models,truth)
        reports[name]=dict(candidates=issues, high_suspicion=any(x["support"]>=3 for x in issues) or len(issues)>=2)
    write_json(args.output,reports)


if __name__=="__main__":
    main()
