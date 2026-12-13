"""Validate representation and backbone diversity before fitting the final ensemble."""
import os
from itertools import product
from pathlib import Path
from statistics import mean
import time

from compare_vlm import heldout, write_json
from data import _read_labels
from ensemble_wevis import fuse
from main import open_dataset
from metrics import evaluate_map
from run_cp7a import cached, combine, load
from run_cp8a import ALL, BASE, FOLD, ROOT as SFT, train, predict
from run_cp8b import ROOT as RL, rollout
from submission_zip import package

ROOT=Path("runs/cp9")


def train_variant(name, base, color, full, sft, rl, infer):
    root=ROOT/name/("full" if full else "fold0")
    data=ALL if full else FOLD
    weights=train(root,data,base,**sft["recipe"],color=color)
    if rl["improved"]:
        weights=rollout(root/"grpo",weights,data,rl["count"],rl["candidates"],
                        rl["friendly"],rl["hard"],color)
    predict(root,weights,"test" if full else "val",infer,color)
    return root


def source(root,split,names,infer):
    views=["normal"]
    if infer["views"]!="single":
        views.append("mirror")
    if infer["views"]=="multiscale":
        views.append("scale")
    return combine([cached(root/v,split,names) for v in views],infer["expected"],infer["presence"])


def fusion(sources,weights,names):
    output=[]
    timing={}
    for i,name in enumerate(names):
        start=time.perf_counter()
        output.append(fuse([boxes[i] for boxes,_ in sources],[[w]*12 for w in weights]))
        timing[name]=sum(s["seconds_by_image"][name] for _,s in sources)+time.perf_counter()-start
    return output,dict(count=len(names),seconds_by_image=timing,mean_seconds=mean(timing.values()),
        mean_boxes=mean(map(len,output)),max_boxes=max(map(len,output)),
        **{k:sum(s[k] for _,s in sources) for k in ("parse_errors","rejected_rows","token_limit_replies")})


def main():
    os.environ["WEVIS_FOLD_DATA"]=str(FOLD)
    sft,rl,infer=(load(p/"selected.json") for p in (SFT,RL,Path("runs/cp7a")))
    selected=RL if rl["improved"] else SFT
    gray_val=selected/(rl["name"] if rl["improved"] else sft["name"])
    names,data=heldout()
    targets=[_read_labels(data[n][3]) for n in names]
    sources=[source(gray_val,"val",names,infer)]
    gray=evaluate_map(sources[0][0],targets)
    proven_anchor=load(Path("runs/cp7a/val-400.json"))["metrics"]["map50_95"]
    variants=[("pseudocolor",BASE,True),("wevis4",BASE.parent/"wevis4",False)]
    singles={"gray":gray}
    for name,base,color in variants:
        fold=train_variant(name,base,color,False,sft,rl,infer)
        candidate=source(fold,"val",names,infer)
        sources.append(candidate)
        singles[name]=evaluate_map(candidate[0],targets)

    # Check pairs as well as triples so the result is independent of model order.
    model_names=["gray",*[v[0] for v in variants]]
    eligible=[singles[name]["map50_95"]>=proven_anchor for name in model_names[1:]]
    grid=[(0.,.5,1.,2.) if good else (0.,) for good in eligible]
    comparisons=[]
    for pair in product(*grid):
        proposed=[1.,*pair]
        active=[i for i,w in enumerate(proposed) if w]
        weights=[proposed[i] for i in active]
        boxes,_=fusion([sources[i] for i in active],weights,names)
        comparisons.append(dict(models=[model_names[i] for i in active],weights=weights,
                                metrics=evaluate_map(boxes,targets)))
    best=max(comparisons,key=lambda x:(x["metrics"]["map50_95"],-len(x["models"])))
    weights=best["weights"]
    included=best["models"]
    write_json(ROOT/"ablation.json",dict(singles=singles,
        tier_anchor=dict(model="cp7a",fold_map=proven_anchor,online=.520),
        comparisons=comparisons,best=best))
    boxes,summary=fusion([sources[model_names.index(n)] for n in included],weights,names)
    write_json(ROOT/"val-400.json",dict(**summary,metrics=evaluate_map(boxes,targets),
               weights=weights,models=included,fold=0))
    names=open_dataset(Path("data/Test1000"),640,labeled=False).names
    test_sources=[source(selected,"test",names,infer)]
    for name,base,color in variants:
        if color or name in included:
            root=train_variant(name,base,color,True,sft,rl,infer)
            if name in included:
                test_sources.append(source(root,"test",names,infer))
    boxes,summary=fusion(test_sources,weights,names)
    records=[dict(name=n,predictions=p,ranking_scores=[b[5] for b in p],parse_error=None)
             for n,p in zip(names,boxes,strict=True)]
    package(names,records,ROOT/"results.zip")
    write_json(ROOT/"results-summary.json",dict(**summary,weights=weights,models=included))


if __name__=="__main__":
    main()
