"""Validate high-resolution and overlapping tile views against the CP11a winner."""
import argparse
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image

from compare_vlm import get_prediction, heldout, write_json
from cp2_size_metrics import RECALL, match_area
from ensemble_wevis import fuse
from main import open_dataset
from metrics import evaluate_map
from run_cp2 import serving
from run_cp7a import load, rows
from run_cp8a import FOLD
from run_cp11a import Experiment, predict, save_records, ROOT as BASE
from run_cp11_inference import weights

ROOT = Path("runs/cp11b")
VIEWS = ("whole1536","asymmetric","tiles")
MODELS = ("gray","wevis4")

def source_weights(model, split, family):
    if family == "sft":
        return weights(model,split)
    if model == "gray":
        stage = "recall" if split == "val" else "full"
        return Path("runs/cp8b")/stage/"round3/merged"
    stage = "fold0" if split == "val" else "full"
    return Path("runs/cp9")/model/stage/"grpo/round3/merged"

def predict_image(name, paths, alias, view, folder):
    target = folder/"samples"/(name+".json")
    if target.is_file():
        return load(target)
    with Image.open(paths[0]) as im:
        w,h = im.size
    crops = [None]
    if view == "tiles":
        # Tile width / height = full extent / (2 - overlap).
        tw,th = round(w/1.82),round(h/1.82)
        crops = [(x,y,x+tw,y+th) for y in (0,h-th) for x in (0,w-tw)]
    boxes, raw = [], []
    start = time.monotonic()
    for crop in crops:
        rec = get_prediction(alias,name,paths,18571,1280,1.08,["<|im_end|>","<|endoftext|>"],
            1536,False,False,False,20,sensor_edge=1080 if view=="asymmetric" else None,crop=crop)
        if rec["parse_error"] or rec["finish_reason"] != "stop":
            write_json(folder/"failed"/(name+".json"),rec)
            raise ValueError((name,rec["parse_error"],rec["finish_reason"]))
        raw.append(dict(crop=crop,record=rec))
        projected = []
        for cls,x,y,bw,bh,score in rows(rec,False,True):
            if crop:
                l,t,r,b = crop
                # Suppress boxes clipped by an interior tile edge; the adjacent tile covers the overlap.
                if ((l and x-bw/2 <= .001) or (t and y-bh/2 <= .001) or
                    (r<w and x+bw/2 >= .999) or (b<h and y+bh/2 >= .999)):
                    continue
                x,y = (l+x*(r-l))/w,(t+y*(b-t))/h
                bw,bh = bw*(r-l)/w,bh*(b-t)/h
            projected.append([cls,x,y,bw,bh,score])
        boxes.append(projected)
    result=fuse(boxes,[[1.]*12]*len(boxes),.55,"present")
    rec=dict(name=name,predictions=result,raw_views=raw,seconds=time.monotonic()-start,
             rejected_rows=sum(item["record"]["rejected_rows"] for item in raw))
    write_json(target,rec)
    return rec

def collect(model,split,family,views,exp,data):
    alias = "cp11b-"+family+"-"+model
    base = ROOT/family/model/split
    base.mkdir(parents=True,exist_ok=True)
    missing = [v for v in views if any(not (base/v/"samples"/(n+".json")).is_file() for n in exp.names)]
    if missing:
        occupied=subprocess.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader"],text=True)
        if occupied.strip():
            raise RuntimeError("GPU occupied: "+occupied)
        with serving(source_weights(model,split,family),alias,base/"server.log"), ThreadPoolExecutor(8) as pool:
            for view in missing:
                list(pool.map(lambda n:predict_image(n,data[n],alias,view,base/view),exp.names))
    return {v:[load(base/v/"samples"/(n+".json")) for n in exp.names] for v in views}

def small_metrics(boxes, targets, pixels):
    grouped = [[] for _ in range(12)]
    counts = np.zeros(12,dtype=int)
    for det,gt,area in zip(boxes,targets,pixels,strict=True):
        det=np.array(det,dtype=float).reshape(-1,6)
        gt=np.asarray(gt,dtype=float).reshape(-1,5)
        for cls in np.union1d(det[:,0],gt[:,0]).astype(int):
            subset=det[det[:,0]==cls]
            count,hits,keep=match_area(subset,gt[gt[:,0]==cls],area)
            counts[cls]+=count
            grouped[cls].append((subset[:,5],hits,keep))
    result=[]
    for cls in np.flatnonzero(counts):
        score,hits,keep=(np.concatenate(v) for v in zip(*grouped[cls]))
        order=np.argsort(-score,kind="stable")
        ap=[]
        for j in (0,5):
            tp=hits[order[keep[order,j]],j].cumsum()
            prec=np.maximum.accumulate((tp/np.arange(1,len(tp)+1))[::-1])[::-1]
            indices=(tp/counts[cls]).searchsorted(RECALL)
            ap.append(float(prec[indices[indices<len(tp)]].sum()/len(RECALL)))
        result.append([hits[:,0].sum()/counts[cls],*ap])
    return dict(zip(("recall50","ap50","ap75"),np.mean(result,axis=0).tolist()),gt=int(counts.sum()))

def main(split):
    exp=Experiment(split)
    cfg=load(BASE/"selected.json")
    family="sft" if cfg.get("families")==["sft"] else "legacy"
    anchor,summary=predict(exp,cfg)
    data=heldout()[1] if split=="val" else dict(zip(exp.names,open_dataset(Path("data/Test1000"),640,labeled=False).samples))
    if split=="val":
        pixels=[]
        for n in exp.names:
            with Image.open(data[n][0]) as im:
                pixels.append(im.width*im.height)
        def metrics(boxes):
            return dict(metrics=evaluate_map(boxes,exp.targets),small=small_metrics(boxes,exp.targets,pixels))
        reports=[dict(view=None,models=[],**summary,**metrics(anchor))]
        views=VIEWS
        models=MODELS
    else:
        best=load(ROOT/"selected.json")
        if not best["view"]:
            return
        views=[best["view"]]
        models=best["models"]
    # Keep the selected view for both core models so CP20 can reuse the cache.
    all_records={m:collect(m,split,family,views,exp,data) for m in MODELS}
    for view in views:
        for active in ([models[:1],models] if split=="val" else [models]):
            records=[all_records[m][view] for m in active]
            boxes=[fuse([base,*[v[i]["predictions"] for v in records]],[[3.]*12,*[[1.]*12 for _ in active]],.65)
                   for i,base in enumerate(anchor)]
            times={n:summary["seconds_by_image"][n]+sum(v[i]["seconds"] for v in records) for i,n in enumerate(exp.names)}
            report=dict(count=len(boxes),view=view,models=list(active),family=family,seconds_by_image=times,
                       mean_seconds=mean(times.values()),mean_boxes=mean(map(len,boxes)),max_boxes=max(map(len,boxes)),
                       parse_errors=0,token_limit_replies=0,
                       source_rejected_rows=summary["source_rejected_rows"]+sum(r["rejected_rows"] for v in records for r in v))
            if split=="val":
                reports.append(dict(**report,**metrics(boxes)))
            else:
                save_records(ROOT,exp.names,boxes,"test")
                write_json(ROOT/"results-summary.json",report)
    if split=="val":
        # Require at least 0.1 mAP point, bounded latency and bounded proposal growth.
        base=reports[0]
        viable=[r for r in reports[1:] if r["metrics"]["map50_95"]>=base["metrics"]["map50_95"]+.001
                and r["mean_boxes"]<=1.5*base["mean_boxes"] and r["mean_seconds"]<=3*base["mean_seconds"]]
        best=max(viable or [base],key=lambda r:r["metrics"]["map50_95"])
        write_json(ROOT/"ablation.json",reports)
        write_json(ROOT/"selected.json",{k:best[k] for k in ("view","models")})
        write_json(ROOT/"val-400.json",best)
        if best["view"]:
            records=[all_records[m][best["view"]] for m in best["models"]]
            boxes=[fuse([b,*[v[i]["predictions"] for v in records]],[[3.]*12,*[[1.]*12 for _ in records]],.65)
                   for i,b in enumerate(anchor)]
            save_records(ROOT,exp.names,boxes,"val")

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("split",choices=["val","test"])
    main(cli.parse_args().split)
