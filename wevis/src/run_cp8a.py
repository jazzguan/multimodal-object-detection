"""Validate the SFT recipe on the scene holdout and refit the selected recipe on Train2000."""
import os
import time
from contextlib import ExitStack
from pathlib import Path

from compare_vlm import heldout, write_json
from data import _read_labels
from main import open_dataset
from metrics import evaluate_map
from run_cp2 import run
from run_cp7a import Inference, combine, load
from submission_zip import package

BASE = Path.home()/"models/w/vlm-five/wevis2"
TRAIN = Path.home()/"models/deployment/venv/bin/python"
FOLD = Path("runs/cp6-folds/fold0")
ALL = Path("runs/cp6-full/data")
ROOT = Path("runs/cp8a")


def train(root, data, base, epochs, cosine=False, mlp=False, flip=False, color=False, extra=()):
    dest = root/"training"
    weights = dest/"merged"
    complete = (weights/"tokenizer.json").is_file() and any(
        (weights/file).is_file() for file in ("model.safetensors", "model.safetensors.index.json"))
    if not complete:
        if dest.exists():
            dest.rename(root/f"training-interrupted-{time.time_ns()}")
        cmd = [TRAIN, "train_wevis.py", "--data",data,"--base",base,"--epochs",str(epochs),
               "--edge","1280","--output",dest]
        if data == ALL:
            cmd.append("--all-train")
        for flag, enabled in [("--cosine",cosine),("--mlp",mlp),("--pseudocolor",color)]:
            if enabled:
                cmd.append(flag)
        if flip:
            cmd += ["--augment","flip"]
        run([*cmd, *extra])
    return weights


def predict(root, weights, split, config, color=False, check_single=False):
    if split=="val":
        names,data = heldout()
        targets = [_read_labels(data[n][3]) for n in names]
    else:
        names = open_dataset(Path("data/Test1000"),640,labeled=False).names
    top=config["expected"] or config["presence"]
    with ExitStack() as stack:
        infer = Inference(weights,root.name,split,names,stack)
        def view(label,edge=1280,mirror=False):
            return infer.view(root/label,config["penalty"],edge=edge,mirror=mirror,posterior=top,color=color)
        sources=[view("normal")]
        if config["views"]!="single":
            sources.append(view("mirror",mirror=True))
        if config["views"]=="multiscale":
            sources.append(view("scale",edge=1080))
    preds, report=combine(sources,config["expected"],config["presence"])
    if split=="val":
        report["metrics"]=evaluate_map(preds,targets)
        if check_single:
            single,_=combine(sources[:1],config["expected"],config["presence"])
            report["single_metrics"]=evaluate_map(single,targets)
        write_json(root/"val-400.json",report)
    else:
        records=[dict(name=n,predictions=p,ranking_scores=[b[5] for b in p],parse_error=None)
                 for n,p in zip(names,preds,strict=True)]
        package(names,records,root/"results.zip")
        write_json(root/"results-summary.json",report)
    return report


def main():
    os.environ["WEVIS_FOLD_DATA"]=str(FOLD)
    infer=load(Path("runs/cp7a/selected.json"))
    results=[]
    def trial(name, **recipe):
        root=ROOT/name
        weights=train(root,FOLD,BASE,**recipe)
        report=predict(root,weights,"val",infer,check_single=True)
        record=dict(name=name,recipe=recipe,weights=str(weights),metrics=report["metrics"],
                    single_metrics=report["single_metrics"])
        results.append(record)
        write_json(ROOT/"ablation.json",results)
        return record
    base=trial("constant2",epochs=2)
    scheduled=trial("cosine2",epochs=2,cosine=True)
    schedule=scheduled["metrics"]["map50_95"]>base["metrics"]["map50_95"]
    for e in (3,4):
        trial(f"epochs{e}",epochs=e,cosine=schedule)
    best=max(results,key=lambda r:r["metrics"]["map50_95"])
    trial("mlp",**best["recipe"],mlp=True)
    best=max(results,key=lambda r:r["metrics"]["map50_95"])
    trial("flip",**best["recipe"],flip=True)
    best=max(results,key=lambda r:r["metrics"]["map50_95"])
    write_json(ROOT/"selected.json",best)
    write_json(ROOT/"val-400.json",load(ROOT/best["name"]/"val-400.json"))
    weights=train(ROOT/"full",ALL,BASE,**best["recipe"])
    predict(ROOT,weights,"test",infer)


if __name__=="__main__":
    main()
