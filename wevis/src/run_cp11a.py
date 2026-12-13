"""Evaluate CP11 candidates on Fold 0 and materialize the selected pipeline."""
import argparse
import math
import os
from functools import lru_cache
from pathlib import Path
from statistics import mean

from compare_vlm import heldout, write_json
from data import _read_labels
from ensemble_wevis import fuse
from main import open_dataset
from metrics import evaluate_map
from run_cp7a import cached, load
from run_cp8a import FOLD
from run_cp11_inference import collect
from submission_zip import package

ROOT = Path("runs/cp11a")
MODELS = ["gray", "pseudocolor", "wevis4"]
VIEWS = ["normal", "mirror", "scale"]
WEIGHTS = {"gray": 1., "pseudocolor": .5, "wevis4": 1., "flip": 1.}

class Experiment:
    def __init__(self, split):
        self.split = split
        if split == "val":
            os.environ["WEVIS_FOLD_DATA"] = str(FOLD)
            self.names, data = heldout()
            self.targets = [_read_labels(data[n][3]) for n in self.names]
        else:
            self.names = open_dataset(Path("data/Test1000"),640,labeled=False).names

    @lru_cache(None)
    def records(self, family, model, view):
        if family == "sft":
            root = ROOT / "sft" / model / self.split
        elif model == "flip":
            root = Path("runs/cp8a/flip")
        elif model == "gray":
            root = Path("runs/cp8b/recall" if self.split == "val" else "runs/cp8b")
        else:
            root = Path("runs/cp9") / model / ("fold0" if self.split=="val" else "full")
        return cached(root / view, self.split, self.names)

    def predict(self, config):
        inputs, weights = [], []
        for family in config["families"]:
            for model in MODELS:
                for view in VIEWS:
                    inputs.append(self.records(family, model, view))
                    weights.append(WEIGHTS[model])
        if config.get("flip"):
            for view in VIEWS:
                inputs.append(self.records("legacy","flip",view))
                weights.append(1.)
        result = []
        times = {}
        for records in zip(*inputs, strict=True):
            sources = []
            for record in records:
                post = record["posterior"]
                presence = post["presence"]
                mode = config.get("score", "legacy")
                if mode != "legacy" and "box_presence" in post:
                    presence = post["box_presence"]
                    if mode == "uncertainty":
                        presence = [p * math.exp(-mean(e)/4-mean(s)/100)
                                    for p,e,s in zip(presence, post["coordinate_entropy"], post["coordinate_std"], strict=True)]
                sources.append([[*b[:5], (p*s)**config.get("power",1.)] for b,p,s in
                                zip(record["predictions"],presence,record["ranking_scores"],strict=True)])
            if config.get("nested"):
                sources = [fuse(sources[i:i+3],[[1.]*12]*3) for i in range(0,len(sources),3)]
                active = weights[::3]
            else:
                active = weights
            result.append(fuse(sources,[[w]*12 for w in active],config.get("iou",.55)))
            times[records[0]["name"]] = sum(r["seconds"] for r in records)
        return result, dict(count=len(result), seconds_by_image=times, mean_seconds=mean(times.values()),
            mean_boxes=mean(map(len,result)), max_boxes=max(map(len,result)),
            parse_errors=sum(bool(r["parse_error"]) for v in inputs for r in v),
            source_rejected_rows=sum(r["rejected_rows"] for v in inputs for r in v),
            token_limit_replies=sum(r["finish_reason"]=="length" for v in inputs for r in v))

def select_per_class(candidates, indices, targets):
    metrics = [evaluate_map([boxes[i] for i in indices], [targets[i] for i in indices])
               for boxes in candidates]
    return [max(range(len(metrics)),key=lambda k:metrics[k]["per_class"].get(c,{}).get("ap",0.))
            for c in range(12)]

def mix(candidates, choices):
    return [sorted((r for c,k in enumerate(choices) for r in candidates[k][i] if r[0]==c),
                   key=lambda r:-r[5])[:100] for i in range(len(candidates[0]))]

def cache_experiment(exp):
    base = dict(families=["legacy"])
    reports = {}
    grid = [base,dict(base,iou=.65),dict(base,power=2.),dict(base,power=2.,iou=.65)]
    candidates = []
    for cfg in [dict(base,nested=True), *grid,dict(base,flip=True)]:
        boxes,_ = exp.predict(cfg)
        reports[str(cfg)] = evaluate_map(boxes,exp.targets)
        if cfg in grid:
            candidates.append(boxes)
    groups = {r["name"]:r["scene_group"] for r in load(FOLD.parent/"groups.json")["images"]}
    assignment = {g:i%2 for i,g in enumerate(sorted({groups[n] for n in exp.names}))}
    pooled = [None]*len(exp.names)
    selections = []
    for side in (0,1):
        train = [i for i,n in enumerate(exp.names) if assignment[groups[n]]!=side]
        choices = select_per_class(candidates,train,exp.targets)
        boxes = mix(candidates,choices)
        for i,n in enumerate(exp.names):
            if assignment[groups[n]]==side:
                pooled[i] = boxes[i]
        selections.append(choices)
    choices = select_per_class(candidates,range(len(exp.names)),exp.targets)
    cv = evaluate_map(pooled,exp.targets)
    flat = reports[str(base)]["map50_95"]
    config = dict(grid=grid,classes=choices) if cv["map50_95"]>flat else base
    write_json(ROOT/"cached-ablation.json",dict(comparisons=reports,grid=grid,fold_choices=selections,
            cross_validated=cv, selected=config, flip_validation_only=True))

def predict(exp,cfg):
    if "grid" not in cfg:
        return exp.predict(cfg)
    outputs = [exp.predict(item) for item in cfg["grid"]]
    boxes = mix([b for b,_ in outputs],cfg["classes"])
    summary = dict(outputs[0][1], mean_boxes=mean(map(len,boxes)),max_boxes=max(map(len,boxes)))
    return boxes,summary

def validate(exp):
    cached_report = load(ROOT/"cached-ablation.json")
    candidates = [dict(families=["legacy"],nested=True), cached_report["selected"], dict(families=["legacy"],iou=.65)]
    for families in (["sft"],["sft","legacy"]):
        for score in ("legacy","continue","uncertainty"):
            for threshold in (.55,.65):
                candidates.append(dict(families=families,score=score,iou=threshold))
    comparisons = []
    for cfg in candidates:
        boxes,summary = predict(exp,cfg)
        metrics = evaluate_map(boxes,exp.targets)
        comparisons.append(dict(config=cfg,metrics=metrics,**summary))
    valid = [r for r in comparisons if not any(r[k] for k in ("parse_errors","token_limit_replies"))]
    best = max(valid,key=lambda r:r["metrics"]["map50_95"])
    baseline = comparisons[0]["metrics"]["per_class"]
    for row in comparisons:
        row["ap_change_vs_cp9"] = {label:row["metrics"]["per_class"][c]["ap"]-baseline[c]["ap"]
                                  for label,c in (("sign",4),("person",0),("bicycle",5),("garbage can",9))}
    write_json(ROOT/"ablation.json",dict(cached=cached_report,comparisons=comparisons,
        note="Fold 0 used for model selection; only per-class grid has scene-grouped out-of-fold evaluation."))
    write_json(ROOT/"selected.json",best["config"])
    write_json(ROOT/"val-400.json",best)
    save_records(ROOT,exp.names,predict(exp,best["config"])[0],"val")

def save_records(root,names,boxes,split):
    records = []
    for n,rows in zip(names,boxes,strict=True):
        record = dict(name=n,predictions=rows,ranking_scores=[r[5] for r in rows],parse_error=None)
        write_json(root/"fused"/split/"samples"/(n+".json"),record)
        records.append(record)
    if split=="test":
        package(names,records,root/"results.zip")

def test():
    cfg = load(ROOT/"selected.json")
    if "sft" in cfg.get("families",[]):
        for model in MODELS:
            collect(model,"test")
    exp = Experiment("test")
    boxes, summary = predict(exp,cfg)
    if any(summary[k] for k in ("parse_errors","token_limit_replies")):
        raise ValueError(summary)
    save_records(ROOT,exp.names,boxes,"test")
    write_json(ROOT/"results-summary.json",summary)

if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage",choices=["cache","val","test"])
    stage = cli.parse_args().stage
    if stage == "test":
        test()
    elif stage == "cache":
        cache_experiment(Experiment("val"))
    else:
        validate(Experiment("val"))
