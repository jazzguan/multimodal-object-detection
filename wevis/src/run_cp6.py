"""Retrain the selected recipe in each scene fold and assemble held-out and test predictions."""
import argparse
import json
import os
import time
from pathlib import Path

from compare_vlm import heldout,write_json
from data import _read_labels
from ensemble_wevis import fuse,ranked
from grouped_folds import folds
from main import open_dataset
from metrics import evaluate_map
from run_cp2 import flags,read_result,run,serving,trial
from submission_zip import package


def load(path):
    return json.loads(Path(path).read_text())


def external_eval(env,weights,alias,config,out,split,extra=()):
    out.mkdir(parents=True,exist_ok=True)
    with serving(weights,alias,out/(split+"-server.log")):
        run([env.eval_python,"compare_vlm.py","--model",alias,"--output",out,"--split",split,
             *flags(config),"--workers",str(env.workers),*extra])


def train_fold(env,meta,stage,config,extra=(),base=None):
    stage.mkdir(parents=True,exist_ok=True)
    merged=stage/"training"/"merged"
    if not (merged/"model.safetensors").exists():
        cmd=[env.train_python,"train_wevis.py","--base",base or env.base,"--data",meta,
             "--output",merged.parent,*flags(config)]
        if config.get("oversample"):
            cmd.append("--oversample")
        if config.get("augment"):
            cmd+=["--augment",*config["augment"]]
        run([*cmd,*extra])
    return merged


def fold_audit(env,meta,out,base_model,config):
    audit=out/"audit"/"labels.json"
    if audit.exists():
        return audit
    root=audit.parent
    sources=[(env.base,"zero",dict(edge=960)),(base_model,"sft",config)]
    if config!={"augment":[],"edge":960}:
        initial=train_fold(env,meta,out/"cp1-audit",dict(edge=960,augment=[]))
        sources.append((initial,"cp1audit",dict(edge=960)))
    folders=[]
    for weights,alias,recipe in sources:
        dest=root/alias
        records=dest/"train-audit"/"samples"
        if len(list(records.glob("*.json")))!=1600:
            external_eval(env,weights,alias,recipe,dest,"train-audit")
        folders.append(records)
    detector=root/"detector.json"
    if not detector.exists():
        for recipe in ("baseline","quality-balanced"):
            dest=root/recipe
            if not (dest/"best.pt").exists() or not (dest/"last.pt").exists():
                run([env.eval_python,"main.py","train","--recipe",recipe,"--run-dir",dest,
                     "--fold-data",meta,"--device","cuda"])
        run([env.eval_python,"detector_records.py","--split","train","--weights",root/"quality-balanced/best.pt",
             "--mirror",root/"baseline/best.pt","--output",detector])
    run([env.eval_python,"audit_labels.py","--vlm",*folders,"--detector",detector,"--output",audit])
    return audit


def fold_model(env,fold,meta,sft,rl_rounds):
    config=sft["config"]
    weights=train_fold(env,meta,fold/"initial",config)
    if "noise_policy" in sft:
        policy=sft["noise_policy"]
        opts=["--rank",str(sft["rank"]),"--scope",sft["scope"],"--noise-policy",policy]
        if policy!="all":
            opts+=["--audit",fold_audit(env,meta,fold,weights,config)]
        weights=train_fold(env,meta,fold/"continue",config,opts,base=weights)
    alias=fold.name+"sft"
    if rl_rounds:
        path=fold/"rl-parent.json"
        write_json(path,dict(model=alias,weights=str(weights),config=config))
        dest=fold/"rl"
        if not (dest/"best.json").exists():
            run([env.eval_python,"grpo_wevis.py","--output",dest,"--parent",path,"--data",meta,
                 "--rounds",str(rl_rounds)])
        result=load(dest/"best.json")
        weights,alias=Path(result["weights"]),result["model"]
    return weights,alias


def views(env,fold,weights,alias,config,split):
    for view,extra in [("normal",[]),("mirror",["--mirror"])]:
        dest=fold/view
        marker=dest/("val-400.json" if split=="val" else "results.zip")
        if not marker.exists():
            external_eval(env,weights,alias,config,dest,split,["--joint",*extra])


def benchmark_workers(env, fold, weights, alias, config):
    destination = env.output/"throughput.json"
    if destination.exists():
        return load(destination)["selected_workers"]
    reports = []
    for workers in (10, 20):
        env.workers = workers
        out = fold/("normal" if workers == 10 else "workers20")
        attempt = 0
        while True:
            report = out/"val-400.json"
            if not report.exists():
                external_eval(env,weights,alias,config,out,"val",["--joint"])
            metrics = load(report)
            if metrics.get("fresh_run_seconds"):
                break
            attempt += 1
            out = fold/f"benchmark-{workers}-fresh-{attempt}"
        reports.append(dict(workers=workers, count=metrics["count"],
                            seconds=metrics["fresh_run_seconds"], map50_95=metrics["metrics"]["map50_95"],
                            parse_errors=metrics["parse_errors"], truncated=metrics["token_limit_replies"]))
    before, after = reports
    selected = 20 if (after["seconds"] < before["seconds"] and after["map50_95"] >= before["map50_95"]-.001
                      and after["parse_errors"] <= before["parse_errors"]) else 10
    write_json(destination,dict(selected_workers=selected, runs=reports,
                                quality_tolerance_map50_95=.001, split="fold0-val400"))
    return selected


def blend(v,d,cal):
    gain=cal["detector_gain"]
    return fuse([v,d],[[float(x>=0) for x in gain],[x if x>=0 else 1 for x in gain]])


def tta(fold,name,cal,split):
    recs=[load(fold/view/split/"samples"/(name+".json")) for view in ("normal","mirror")]
    if any(r["parse_error"] for r in recs):
        raise ValueError("Unparseable fold prediction "+name)
    started=time.perf_counter()
    p=[ranked(r,cal["powers"],cal["temperatures"]) for r in recs]
    fused=fuse(p,[[1.]*12]*2)
    seconds=sum(r["seconds"] for r in recs)+(time.perf_counter()-started)
    return fused,seconds,sum(r["finish_reason"]=="length" for r in recs)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base",type=Path,required=True)
    cli.add_argument("--output",type=Path,default=Path("runs/cp6"))
    cli.add_argument("--train-python",default=str(Path.home()/"models/deployment/venv/bin/python"))
    cli.add_argument("--eval-python",default=str(Path.home()/"kaggle/.venv/bin/python"))
    env=cli.parse_args()
    env.workers=10
    root=env.output
    root.mkdir(exist_ok=True,parents=True)
    official,data=heldout()
    cal=load("runs/cp5/calibration.json")
    recipe_choices=[load("runs/cp2/ablation.json")["best"],load("runs/cp3/ablation.json")["best"],load("runs/cp4/best.json")]
    chosen=max(recipe_choices,key=lambda r:r["metrics"]["map50_95"])
    rl_rounds=int(chosen["model"].removeprefix("grpo")) if chosen["model"].startswith("grpo") else 0
    sft=recipe_choices[1] if rl_rounds else chosen
    groups=Path("runs/cp6-folds")
    if not (groups/"groups.json").exists():
        folds(groups,Path("runs/split.json"))
    oof={}
    per_fold=[]
    for idx in range(5):
        fold=root/f"fold{idx}"
        meta=groups/f"fold{idx}"
        os.environ["WEVIS_FOLD_DATA"]=str(meta.resolve())
        names=[r["name"] for r in load(meta/"val.json")]
        weights,alias=fold_model(env,fold,meta,sft,rl_rounds)
        if idx==0:
            env.workers=benchmark_workers(env,fold,weights,alias,sft["config"])
        for split in ("val","test"):
            views(env,fold,weights,alias,sft["config"],split)
        preds=[]
        for n in names:
            if n in oof:
                raise ValueError("Held-out prediction reused")
            oof[n]=tta(fold,n,cal,"val")
            preds.append(oof[n][0])
        per_fold.append(evaluate_map(preds,[_read_labels(data[n][3]) for n in names]))
        write_json(root/"fold-metrics.json",per_fold)
    del os.environ["WEVIS_FOLD_DATA"]
    if oof.keys()!=data.keys():
        raise ValueError("OOF predictions do not cover Train2000")
    detval=load("runs/cp5/detector-val.json")
    targets=[_read_labels(data[n][3]) for n in official]
    det_seconds=load("runs/cp5/detector-val.timing.json")
    hist=[]
    timing={}
    for n in official:
        stem=Path(n).stem
        started=time.perf_counter()
        hist.append(blend(oof[n][0],detval[stem],cal))
        timing[n]=oof[n][1]+det_seconds[stem]+(time.perf_counter()-started)
    report=dict(count=400,metrics=evaluate_map(hist,targets),model=chosen["model"],
                oof2000_vlm=evaluate_map([oof[n][0] for n in data],[_read_labels(data[n][3]) for n in data]),
                fold_metrics=per_fold,parse_errors=0,token_limit_replies=sum(oof[n][2] for n in official),
                seconds_by_image=timing,calibration=cal,
                timing_scope="sum of view request durations, amortized detector batch time and fusion",
                protocol="Historical 400: out-of-fold VLM + existing held-out supervised detector; Test1000: five-fold VLM WBF + detector.")
    write_json(root/"val-400.json",report)
    test=open_dataset(Path("data/Test1000"),640,labeled=False)
    dettest=load("runs/cp5/detector-test.json")
    records=[]
    for n in test.names:
        models=[tta(root/f"fold{i}",n,cal,"test")[0] for i in range(5)]
        pred=blend(fuse(models,[[1.]*12]*5),dettest[Path(n).stem],cal)
        records.append(dict(name=n,predictions=pred,ranking_scores=[r[-1] for r in pred],parse_error=None))
    package(test.names,records,root/"results.zip")


if __name__=="__main__":
    main()
