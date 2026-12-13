"""Audit training annotations, then compare noise policies and parameter scopes."""
import argparse
import json
from pathlib import Path

from run_cp2 import evaluate, read_result, run, serving, trial


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--base",type=Path,required=True)
    cli.add_argument("--output",type=Path,default=Path("runs/cp3"))
    cli.add_argument("--train-python",default=str(Path.home()/"models/deployment/venv/bin/python"))
    cli.add_argument("--eval-python",default=str(Path.home()/"kaggle/.venv/bin/python"))
    args=cli.parse_args()
    root=args.output
    root.mkdir(parents=True,exist_ok=True)
    parent=json.loads(Path("runs/cp2/ablation.json").read_text())["best"]
    config=parent["config"]
    sources=[(args.base,"wevis2",{}),(Path("runs/cp1/merged"),"cp1",{})]
    cp2=Path(parent["weights"])
    if cp2!=sources[-1][0]:
        sources.append((cp2,parent["model"],config))
    audit=root/"labels.json"
    if not audit.exists():
        folders=[]
        for source,alias,recipe in sources:
            out=root/"audit"/alias
            out.mkdir(parents=True,exist_ok=True)
            samples=out/"train-audit"/"samples"
            if not samples.exists() or len(list(samples.glob("*.json")))!=1600:
                evaluate(args,source,alias,dict(edge=960,**{k:v for k,v in recipe.items() if k!="edge"}) |
                         {"edge":recipe.get("edge",960)},out,"train-audit")
            folders.append(samples)
        det=root/"audit"/"detector.json"
        if not det.exists():
            run([args.eval_python,"detector_records.py","--split","train","--output",det])
        run([args.eval_python,"audit_labels.py","--vlm",*folders,"--detector",det,"--output",audit])
    args.base=cp2
    records=[]
    policies=["all","downweight","clean"]
    for policy in policies:
        current=trial(args,root/policy,config,["--noise-policy",policy,"--audit",str(audit)])
        current.update(noise_policy=policy,scope="lora",rank=16)
        records.append(current)
    winner=max(records,key=lambda r:r["metrics"]["map50_95"])
    for scope,rank in [("lora",32),("vision",16),("full",16)]:
        name=scope if scope!="lora" else "rank32"
        policy=winner["noise_policy"]
        current=trial(args,root/name,config,["--noise-policy",policy,"--audit",str(audit),
                                           "--scope",scope,"--rank",str(rank)])
        current.update(noise_policy=policy,scope=scope,rank=rank)
        records.append(current)
    best=max([parent,*records],key=lambda r:r["metrics"]["map50_95"])
    (root/"ablation.json").write_text(json.dumps(dict(best=best,trials=records),indent=2))
    out=Path(best["output"])
    if not (out/"results.zip").exists():
        evaluate(args,best["weights"],best["model"],best["config"],out,"test")


if __name__=="__main__":
    main()
