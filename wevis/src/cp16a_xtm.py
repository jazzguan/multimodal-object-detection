"""Evaluate the three locked detector fusions for a specified OOF and test cache."""
import argparse
from pathlib import Path
import importlib.util
import numpy as np
from register_cp16a import CP14,DATA,REG,GROUPS
from import_module import read_json,save,stats,manifests,digest
from eval_module_pool import audit

def historical_module(name):
    path=Path(__file__).with_name(name+".py")
    spec=importlib.util.spec_from_file_location("history_"+name,path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def main():
    cli=argparse.ArgumentParser()
    for name in ("val","test","output"):
        cli.add_argument("--"+name,type=Path,required=True)
    cli.add_argument("--package",action="store_true")
    args=cli.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    hist=historical_module("run_cp14b")
    fusion=historical_module("fuse_teammate")
    historical=read_json(CP14/"calibration-val.json")
    ref={Path(n).stem:r for n,r in zip(historical["names"],historical["cp9"],strict=True)}
    val=read_json(args.val)
    test=read_json(args.test)
    assert val.keys()==ref.keys()
    tm=hist.load_val_json(hist.TM/"epoch1-salience-small.agreement.val(1).json","xyxy")
    subsets=hist.blind_sets(sorted(val.keys()&tm.keys()))
    fit=sorted(val.keys()-tm.keys())
    ref_test=hist.load_zip_predictions(hist.ARCHIVE/"feat-wevis2-enhance-343df49/cp9/results.zip")
    det=hist.load_zip_predictions(hist.TM/"results(1).zip")
    prev=hist.load_zip_predictions(CP14.parent/"cp14b/results.zip")
    _,sizes=manifests(DATA,GROUPS,Path("split-groups.json"))
    ids=sorted(sizes["Test1000"])
    assert set(ids)==test.keys()==det.keys()==ref_test.keys()==prev.keys()
    def align(raw,anchor,names):
        x=hist.quantiles([raw[n] for n in names])
        y=np.minimum(1.,2.2*hist.quantiles([anchor[n] for n in names]))
        knots=np.r_[0,x,1]
        assert np.all(np.diff(knots)>0)
        aligned=hist.calibrate(raw,knots,np.r_[0,y,1])
        actual=hist.quantiles([aligned[n] for n in names])
        err=abs(actual-y)
        return aligned,dict(source=x.tolist(),target=y.tolist(),actual=actual.tolist(),error=err.tolist(),max_error=float(max(err)))
    cv,av=align(val,ref,fit)
    ct,at=align(test,ref_test,ids)
    quant=dict(percentiles=hist.Q.tolist(),fit_images=len(fit),exclude_overlap=77,val=av,test=at,det_min_conf=.010,
               tm_before=sum(map(len,det.values())),tm_after=sum(r[5]>=.010 for rows in det.values() for r in rows))
    assert max(av["max_error"],at["max_error"])<.005
    save(args.output/"quantile-audit.json",quant)
    reference=stats(prev,sizes["Test1000"])
    variants={}
    predictions={}
    for tag in ("X0","X1","X2"):
        def merge(a,b):
            return fusion.fuse_pair(a,b,vlm_scale=1.,iou_thr=.70,w_vlm=1.8 if tag=="X1" else 1.5,
                                    w_det=1.,det_min_conf=.010,box_det_mult=1.,area_coordinates=tag=="X2")
        results={}
        for subset,stems in subsets.items():
            gt=[hist.read_gt(DATA/"Train2000/labels"/(n+".txt")) for n in stems]
            m=hist.evaluate_map([merge(cv[n],tm[n]) for n in stems],gt)
            results[subset]=dict(images=len(stems),gt=sum(map(len,gt)),fused_map=m["map50_95"])
        predictions[tag]={n:merge(ct[n],det[n])[:100] for n in ids}
        drift=audit(stats(predictions[tag],sizes["Test1000"]),reference)
        variants[tag]=dict(double_blind_val=results,audit_vs_cp14b=drift)
    def improvement(tag):
        return min(variants[tag]["double_blind_val"][s]["fused_map"]-variants["X0"]["double_blind_val"][s]["fused_map"] for s in subsets)
    eligible=[tag for tag in ("X1","X2") if improvement(tag)>=.0035 and variants[tag]["audit_vs_cp14b"]["passed"]]
    chosen=max(eligible,key=improvement) if eligible else "X0"
    save(args.output/"ablation-doubleblind.json",dict(variants=variants,stems=subsets))
    summary=dict(selected=chosen,**variants[chosen],tm_sha256=digest(hist.TM/"results(1).zip"))
    if args.package and summary["audit_vs_cp14b"]["passed"]:
        summary["test"]=fusion.write_and_verify_zip(predictions[chosen],ids,args.output/"results.zip")
    save(args.output/"results-summary.json",summary)
    print(chosen,summary["double_blind_val"],flush=True)
if __name__=="__main__":
    main()
