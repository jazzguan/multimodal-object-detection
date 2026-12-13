"""Fixed-percentile, zero-DoF rank calibration and three predeclared detector fusion variants."""
import os
from pathlib import Path
import re
import numpy as np
from cp14_cache import load, save
from fuse_teammate import (evaluate_map, fuse_pair, load_val_json, load_zip_predictions,
                            read_gt, sha256_file, write_and_verify_zip)

A=Path("runs/cp14a")
B=Path("runs/cp14b")
TM=Path("../teammate")
ARCHIVE=Path("../resultszip")
DATA=Path(os.environ.get("WEVIS_DATA", "../../data"))
Q=np.array([.10,.25,.50,.75,.90,.99])
OPTIONS=dict(B0={},B1=dict(consensus_mult=1.12),B2=dict(area_coordinates=True))


def quantiles(boxes):
    return np.quantile([r[5] for rr in boxes for r in rr],Q)


def calibrate(data,x,y):
    return {k:[[*r[:5],float(np.interp(r[5],x,y))] for r in rr] for k,rr in data.items()}


def infer(v,d,tag):
    return fuse_pair(v,d,vlm_scale=1.,iou_thr=.70,w_vlm=1.5,w_det=1.,det_min_conf=.010,**OPTIONS[tag])


def blind_sets(common):
    train={Path(s.strip()).stem for s in (TM/"multimodal-object-detection/work/splits/train.txt").read_text().splitlines() if s.strip()}
    def prefix(s):
        match=re.fullmatch(r"(.+?)_\d+",s)
        return match[1] if match else None
    pref={prefix(s) for s in train if prefix(s)}
    nums={int(s) for s in train if s.isdigit()}
    def clean(s):
        if s in train or prefix(s) in pref:
            return False
        return not s.isdigit() or all(int(s)+d not in nums for d in range(-5,6))
    selected=[k for k in common if clean(k)]
    if (len(selected),len(common))!=(29,77):
        raise ValueError(("unexpected blind sets",len(selected),len(common)))
    return dict(unleaked_double_blind=selected,all_double_blind=common)


def main():
    reference=load(A/"calibration-val.json")
    names=reference["names"]
    def mapping(rows):
        return {Path(n).stem:r for n,r in zip(names,rows,strict=True)}
    cp9=mapping(reference["cp9"])
    raw=dict(cp14a=mapping([load(A/"val"/(n+".json"))["predictions"] for n in names]),cp11b=mapping(reference["cp11b"]))
    tm=load_val_json(TM/"epoch1-salience-small.agreement.val(1).json","xyxy")
    common=sorted(set(cp9)&set(tm))
    subsets=blind_sets(common)
    fit=sorted(set(cp9)-set(common))
    ys=np.minimum(1.,2.2*quantiles([cp9[k] for k in fit]))
    target=np.r_[0.,ys,1.]
    audit=dict(quantiles=Q.tolist(),fit_images=len(fit),excluded_overlap=len(common),target_val=ys.tolist(),sources={})
    ablation={}
    for key,data in raw.items():
        knots=np.r_[0.,quantiles([data[k] for k in fit]),1.]
        if np.any(np.diff(knots)<=0):
            raise ValueError(knots)
        calibrated=calibrate(data,knots,target)
        actual=quantiles([calibrated[k] for k in fit])
        error=float(abs(actual-ys).max())
        if error>=.01:
            raise ValueError(("calibration",error))
        audit["sources"][key]=dict(knots=knots.tolist(),actual_val=actual.tolist(),max_val_error=error)
        ablation[key]={}
        for tag in OPTIONS:
            fused={k:infer(calibrated[k],tm[k],tag) for k in common}
            ablation[key][tag]={}
            for subset,keys in subsets.items():
                gt=[read_gt(DATA/"Train2000/labels"/(k+".txt")) for k in keys]
                m=evaluate_map([fused[k] for k in keys],gt)
                ablation[key][tag][subset]=dict(images=len(keys),gt=sum(map(len,gt)),fused_map=m["map50_95"])
    save(B/"ablation-doubleblind.json",dict(metrics=ablation,stems=subsets))
    a=ablation["cp14a"]
    qualifying=[tag for tag in ("B1","B2") if all(a[tag][s]["fused_map"]-a["B0"][s]["fused_map"]>=.004 for s in subsets)]
    choice=max(qualifying,key=lambda tag:min(a[tag][s]["fused_map"]-a["B0"][s]["fused_map"] for s in subsets)) if qualifying else "B0"
    anchor=ARCHIVE/"feat-wevis2-enhance-343df49/cp9/results.zip"
    anchor_boxes=load_zip_predictions(anchor)
    reference_test=np.minimum(1.,2.2*quantiles(anchor_boxes.values()))
    detectors=load_zip_predictions(TM/"results(1).zip")
    visible=sorted(p.stem for p in (DATA/"Test1000/visible").iterdir() if p.suffix.lower() in (".png",".jpeg",".jpg"))
    audit["anchor_test_sha256"]=sha256_file(anchor)
    audit["target_test"]=reference_test.tolist()
    audit["tm_before"]=sum(map(len,detectors.values()))
    audit["tm_after"]=sum(r[5]>=.01 for rr in detectors.values() for r in rr)
    for k,path in dict(cp11b=ARCHIVE/"feat-cp11-vlm-post-8b70981/cp11b/results.zip",cp14a=A/"results.zip").items():
        data=load_zip_predictions(path)
        if any(set(z)!=set(visible) for z in (data,detectors,anchor_boxes)):
            raise ValueError("test image mismatch")
        # The inference operator computes the same six fixed order statistics
        # on each input cohort. The recipe and fusion choice use validation only.
        transferred=calibrate(data,audit["sources"][k]["knots"],target)
        transfer_q=quantiles(transferred.values())
        test_knots=np.r_[0.,quantiles(data.values()),1.]
        if np.any(np.diff(test_knots)<=0):
            raise ValueError("duplicate test percentile anchors")
        cal=calibrate(data,test_knots,np.r_[0.,reference_test,1.])
        q=quantiles(cal.values())
        audit["sources"][k].update(test_knots=test_knots.tolist(),frozen_val_transfer_error=float(abs(transfer_q-reference_test).max()))
        audit["sources"][k].update(actual_test=q.tolist(),max_test_error=float(abs(q-reference_test).max()),test_boxes=sum(map(len,data.values())))
        if k=="cp14a":
            if abs(q-reference_test).max()>=.01:
                choice="B0"
            output={n:infer(cal[n],detectors[n],choice) for n in visible}
    summary=write_and_verify_zip(output,visible,B/"results.zip")
    save(B/"quantile-audit.json",audit)
    save(B/"results-summary.json",dict(selected=choice,double_blind_val=a[choice],test=summary,
         test_quantile_error=audit["sources"]["cp14a"]["max_test_error"],tm_sha256=sha256_file(TM/"results(1).zip")))


if __name__=="__main__":
    main()
