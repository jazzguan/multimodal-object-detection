"""Run CP7a on Fold 0, then apply the selected decoding and views to Test1000."""
import json
import os
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image
from cp2_size_metrics import match_area

from compare_vlm import heldout, write_json
from data import _read_labels
from ensemble_wevis import fuse
from main import open_dataset
from metrics import evaluate_map
from run_cp2 import run, serving
from submission_zip import package

ROOT = Path("runs/cp7a")
FOLD = Path("runs/cp6/fold0")
FULL = Path("runs/cp6-full")


def load(path):
    return json.loads(path.read_text())


def cached(path, split, names):
    rows = [load(path / split / "samples" / (name + ".json")) for name in names]
    if any(r["name"] != name or r["parse_error"] for r, name in zip(rows, names)):
        raise ValueError(f"Invalid prediction in {path}")
    return rows


class Inference:
    def __init__(self, weights, alias, split, names, stack):
        self.weights, self.alias = weights, alias
        self.split, self.names, self.stack = split, names, stack
        self.started = False

    def view(self, path, penalty, edge=1280, mirror=False, posterior=False, joint=False, color=False, classes=None):
        marker = "val-400.json" if self.split == "val" else "results.zip"
        if not (path / marker).exists():
            path.mkdir(parents=True, exist_ok=True)
            if not self.started:
                self.stack.enter_context(serving(self.weights, self.alias, path / "server.log"))
                self.started = True
            cmd = [sys.executable, "compare_vlm.py", "--model", self.alias, "--split", self.split,
                   "--output", path, "--edge", str(edge), "--penalty", str(penalty)]
            if classes:
                cmd += ["--classes", *map(str, classes)]
            if color:
                cmd.append("--pseudocolor")
            if mirror:
                cmd.append("--mirror")
            if posterior:
                cmd += ["--top-logprobs", "20"]
            if joint:
                cmd.append("--joint")
            run(cmd)
        return cached(path, self.split, self.names)


def rows(record, expected, presence):
    posterior = record.get("posterior") or {}
    boxes = posterior["expected_boxes"] if expected else record["predictions"]
    scores = record["ranking_scores"]
    if presence:
        scores = [a*b for a,b in zip(scores, posterior["presence"], strict=True)]
    return [[*b[:5], s] for b,s in zip(boxes, scores, strict=True)]


def combine(views, expected=False, presence=False, threshold=.55, weights=None):
    predictions, seconds = [], {}
    for records in zip(*views, strict=True):
        name = records[0]["name"]
        if any(r["name"] != name for r in records):
            raise ValueError("Different image ordering")
        start = time.perf_counter()
        sources = [rows(r, expected, presence) for r in records]
        output = fuse(sources, [[w]*12 for w in (weights or [1.]*len(views))], threshold)
        predictions.append(output)
        seconds[name] = sum(r["seconds"] for r in records) + time.perf_counter()-start
    counts = sorted(map(len, predictions))
    return predictions, dict(count=len(counts), mean_boxes=mean(counts), max_boxes=max(counts),
        median_boxes=counts[len(counts)//2], empty=counts.count(0), seconds_by_image=seconds,
        mean_seconds=mean(seconds.values()), parse_errors=sum(bool(r["parse_error"]) for v in views for r in v),
        rejected_rows=sum(r["rejected_rows"] for v in views for r in v),
        token_limit_replies=sum(r["finish_reason"]=="length" for v in views for r in v))


def validation():
    names, data = heldout()
    targets = [_read_labels(data[n][3]) for n in names]
    pixels = []
    for n in names:
        with Image.open(data[n][0]) as im:
            pixels.append(im.width * im.height)
    reports = {}
    def measure(label, views, expected=False, presence=False):
        pred, report = combine(views, expected, presence)
        report["metrics"] = evaluate_map(pred, targets)
        small_count = hits50 = hits75 = 0
        for boxes, target, area in zip(pred, targets, pixels, strict=True):
            gt = target.double().numpy()
            detected = np.asarray(boxes).reshape(-1,6)
            for cls in np.unique(gt[:,0]):
                count, hits, _ = match_area(detected[detected[:,0]==cls], gt[gt[:,0]==cls], area)
                small_count += int(count)
                hits50 += int(hits[:,0].sum())
                hits75 += int(hits[:,5].sum())
        report["small_targets"] = dict(gt=small_count, recall50=hits50/max(1,small_count),
                                       recall75=hits75/max(1,small_count))
        reports[label] = report
        write_json(ROOT / "ablations.json", reports)
        return report["metrics"]["map50_95"]

    with ExitStack() as stack:
        model = load(FOLD / "rl/best.json")
        infer = Inference(model["weights"], model["model"], "val", names, stack)
        baseline = cached(FOLD / "normal", "val", names)
        original = measure("baseline", [baseline])
        unpenalized = infer.view(ROOT / "fold0-penalty1", 1., joint=True)
        improved = measure("penalty1", [unpenalized]) > original
        penalty = 1. if improved else 1.08
        posterior = infer.view(ROOT / "fold0-posterior", penalty, posterior=True)
        configs = [(False,False),(True,False),(False,True),(True,True)]
        modes = ["argmax", "expected", "presence", "expected-presence"]
        scores = [measure(mode, [posterior], *cfg) for mode,cfg in zip(modes, configs)]
        expected, presence = configs[scores.index(max(scores))]
        use_top = expected or presence
        norm = posterior if use_top else (unpenalized if improved else baseline)
        mirrored = (cached(FOLD / "mirror", "val", names) if not improved and not use_top else
                    infer.view(ROOT / "fold0-mirror", penalty, mirror=True, posterior=use_top))
        scale = infer.view(ROOT / "fold0-1080", penalty, edge=1080, posterior=use_top)
        views = [[norm], [norm,mirrored], [norm,mirrored,scale]]
        view_names = ["single","mirror","multiscale"]
        scores = [measure(name, v, expected, presence) for name,v in zip(view_names,views)]
        best = view_names[scores.index(max(scores))]
    config = dict(penalty=penalty, expected=expected, presence=presence, views=best)
    write_json(ROOT / "selected.json",config)
    write_json(ROOT / "val-400.json",dict(**reports[best],fold=0,config=config))
    return config


def test(config):
    names = open_dataset(Path("data/Test1000"), 640, labeled=False).names
    penalty = config["penalty"]
    top = config["expected"] or config["presence"]
    with ExitStack() as stack:
        infer = Inference(FULL / "training/merged", "cp6-full", "test", names, stack)
        norm = (cached(FULL, "test", names) if not top and penalty == 1.08 else
                infer.view(ROOT / "full-normal", penalty, posterior=top))
        views = [norm]
        if config["views"] != "single":
            views.append(infer.view(ROOT / "full-mirror", penalty, mirror=True, posterior=top))
        if config["views"] == "multiscale":
            views.append(infer.view(ROOT / "full-1080", penalty, edge=1080, posterior=top))
    pred, summary = combine(views, config["expected"], config["presence"])
    records = [dict(name=n,predictions=p,ranking_scores=[b[5] for b in p],parse_error=None)
               for n,p in zip(names,pred,strict=True)]
    package(names,records,ROOT / "results.zip")
    write_json(ROOT / "results-summary.json",dict(**summary,config=config,baseline_mean_boxes=4.402))


if __name__ == "__main__":
    os.environ["WEVIS_FOLD_DATA"] = "runs/cp6-folds/fold0"
    ROOT.mkdir(parents=True, exist_ok=True)
    test(validation())
