"""Tune two-view WBF on held-out predictions and combine four folds with CP6-full."""
import os
from pathlib import Path
from contextlib import ExitStack

from compare_vlm import heldout, write_json
from data import _read_labels
from ensemble_wevis import fuse
from main import open_dataset
from metrics import evaluate_map
from run_cp7a import cached, Inference, rows, load, FULL
from submission_zip import package
from statistics import mean
import time

ROOT = Path("runs/cp7b")
FOLDS = [Path(f"runs/cp6/fold{i}") for i in range(4)]


def evaluate(sets, threshold, rule, weights):
    outputs, seconds = [], {}
    for records in zip(*sets, strict=True):
        start = time.perf_counter()
        sources = [rows(r,False,False) for r in records]
        outputs.append(fuse(sources, [[w]*12 for w in weights], threshold, rule))
        seconds[records[0]["name"]] = sum(r["seconds"] for r in records) + time.perf_counter()-start
    return outputs, seconds


def validate():
    ROOT.mkdir(parents=True,exist_ok=True)
    candidates = [(threshold, rule) for threshold in (.55,.45,.65) for rule in ("all","present")]
    validation = {c:[] for c in candidates}
    fold_reports = {}
    truths = []
    for index, fold in enumerate(FOLDS[:2]):
        os.environ["WEVIS_FOLD_DATA"] = f"runs/cp6-folds/fold{index}"
        names, data = heldout()
        targets = [_read_labels(data[n][3]) for n in names]
        truths.extend(targets)
        sets = [cached(fold/v,"val",names) for v in ("normal","mirror")]
        for config in candidates:
            preds, seconds = evaluate(sets,*config,[1.,1.])
            validation[config].extend(preds)
            fold_reports[index,config] = dict(count=len(names),metrics=evaluate_map(preds,targets),
                seconds_by_image=seconds,parse_errors=0,
                rejected_rows=sum(r["rejected_rows"] for v in sets for r in v),
                token_limit_replies=sum(r["finish_reason"]=="length" for v in sets for r in v))
    results = [dict(threshold=t,score_rule=r,metrics=evaluate_map(validation[t,r],truths),
                    fold0=fold_reports[0,(t,r)]["metrics"],fold1=fold_reports[1,(t,r)]["metrics"])
               for t,r in candidates]
    choice=max(results,key=lambda v:v["metrics"]["map50_95"])
    threshold, rule = choice["threshold"], choice["score_rule"]
    write_json(ROOT/"ablations.json",results)
    write_json(ROOT/"val-400.json",dict(**fold_reports[0,(threshold,rule)],fold=0,
        scope="Two-view WBF within held-out fold; cross-model Test1000 ensemble has no independent CV",
        selection_oof800=choice))
    return threshold, rule


def main():
    threshold, rule = validate()
    names=open_dataset(Path("data/Test1000"),640,labeled=False).names
    with ExitStack() as stack:
        last=FOLDS[-1]
        model=load(last/"rl/best.json")
        Inference(model["weights"],model["model"],"test",names,stack).view(last/"mirror",1.08,mirror=True,joint=True)
    sets=[cached(FULL,"test",names)]
    with ExitStack() as stack:
        infer=Inference(FULL/"training/merged","cp6-full","test",names,stack)
        cp7a=Path("runs/cp7a/full-mirror")
        if (cp7a/"results.zip").exists() and load(cp7a/"recipe.json")["repetition_penalty"] == 1.08:
            # The top-logprobs cache also retains the original integer boxes and scores.
            sets.append(cached(cp7a,"test",names))
        else:
            sets.append(infer.view(ROOT/"full-mirror",1.08,mirror=True))
    for fold in FOLDS:
        sets.extend(cached(fold/v,"test",names) for v in ("normal","mirror"))
    weights=[2.,2.]+[1.]*8
    preds,seconds=evaluate(sets,threshold,rule,weights)
    counts=sorted(map(len,preds))
    recs=[dict(name=n,predictions=p,ranking_scores=[r[5] for r in p],parse_error=None)
          for n,p in zip(names,preds,strict=True)]
    package(names,recs,ROOT/"results.zip")
    write_json(ROOT/"results-summary.json",dict(count=len(names),weights=weights,threshold=threshold,
        score_rule=rule,mean_boxes=mean(counts),median_boxes=counts[500],p95_boxes=counts[949],
        max_boxes=max(counts),empty=counts.count(0),seconds_by_image=seconds,
        rejected_rows=sum(r["rejected_rows"] for v in sets for r in v),
        token_limit_replies=sum(r["finish_reason"]=="length" for v in sets for r in v),parse_errors=0))


if __name__=="__main__":
    main()
