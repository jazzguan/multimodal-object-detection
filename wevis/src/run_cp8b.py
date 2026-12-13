"""Compare reward and rollout scale before applying GRPO to the all-data SFT model."""
import argparse
import math
import os
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from compare_vlm import write_json
from grpo_wevis import sample, update
from run_cp2 import serving, run
from run_cp7a import load
from run_cp8a import ROOT as SFT, ALL, FOLD, TRAIN, predict

ROOT=Path("runs/cp8b")


def choose(data, count, hard):
    rng=random.Random(42)
    def priority(name):
        text=data[name]["answer"]
        boxes=sum(text.count("<ref>"+cls+"</ref><box><") for cls in ("person","sign","bicycle"))
        density=sum(c.isdigit() for c in text)/12
        weight=(1+boxes+.1*min(50,density)) if hard else 1
        return -math.log(max(1e-15,rng.random()))/weight
    return sorted(sorted(data),key=priority)[:count]


def rollout(root, weights, manifest, count, candidates, friendly, hard, color=False):
    config=dict(edge=1280,recall_friendly=friendly,pseudocolor=color)
    data={r["name"]:r for r in load(manifest/"train.json")}
    selected=choose(data,count,hard)
    if len(selected)!=count or set(selected)&{r["name"] for r in load(manifest/"val.json")}:
        raise ValueError("Incomplete or overlapping training selection")
    for i in range(3):
        stage=root/f"round{i+1}"
        stage.mkdir(parents=True,exist_ok=True)
        merged=stage/"merged"
        if not (merged/"tokenizer.json").is_file():
            names=selected[count*i//3:count*(i+1)//3]
            cache=stage/"samples"
            cache.mkdir(exist_ok=True)
            missing=[(i,n) for i,n in enumerate(names) if not (cache/(n+".json")).exists()]
            alias=root.name+f"-r{i+1}"
            if missing:
                with serving(weights,alias,stage/"server.log"), ThreadPoolExecutor(4) as pool:
                    def generate(pair):
                        j,n=pair
                        result=sample(data[n],alias,config,candidates,42+i*count+j)
                        write_json(cache/(n+".json"),result)
                    list(pool.map(generate,missing))
            job=dict(parent=str(weights),config=config,groups=[load(cache/(n+".json")) for n in names])
            write_json(stage/"rollout.json",job)
            run([TRAIN,__file__,"--update",stage,"--manifest",manifest])
        weights=merged
    return weights


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--update",type=Path)
    parser.add_argument("--manifest",type=Path)
    args=parser.parse_args()
    if args.update:
        job=load(args.update/"rollout.json")
        data={r["name"]:r for r in load(args.manifest/"train.json")}
        update(args,job["parent"],job["config"],job["groups"],data,args.update)
        return
    os.environ["WEVIS_FOLD_DATA"]=str(FOLD)
    base=load(SFT/"selected.json")
    infer=load(Path("runs/cp7a/selected.json"))
    results=[]
    def trial(name,count,candidates,friendly,hard):
        root=ROOT/name
        weights=rollout(root,Path(base["weights"]),FOLD,count,candidates,friendly,hard)
        report=predict(root,weights,"val",infer)
        result=dict(name=name,count=count,candidates=candidates,friendly=friendly,hard=hard,
                    weights=str(weights),metrics=report["metrics"],mean_boxes=report["mean_boxes"])
        results.append(result)
        write_json(ROOT/"ablations.json",results)
        return result
    legacy=trial("legacy",192,4,False,False)
    friendly=trial("recall",192,4,True,False)
    use_friendly=friendly["metrics"]["map50_95"]>legacy["metrics"]["map50_95"]
    trial("expanded",600,6,use_friendly,True)
    best=max(results,key=lambda v:v["metrics"]["map50_95"])
    improved=best["metrics"]["map50_95"]>base["metrics"]["map50_95"]
    write_json(ROOT/"selected.json",dict(**best,improved=improved))
    if improved:
        weights=rollout(ROOT/"full",SFT/"full/training/merged",ALL,best["count"],best["candidates"],
                        best["friendly"],best["hard"])
        write_json(ROOT/"val-400.json",load(ROOT/best["name"]/"val-400.json"))
        predict(ROOT,weights,"test",infer)


if __name__=="__main__":
    main()
