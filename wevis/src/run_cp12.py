"""Validate Qwen and Gemma separately, promoting only measured incremental gains."""
import argparse
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from compare_vlm import get_prediction, heldout, write_json
from data import _read_labels
from main import open_dataset
from phase3_fusion import baseline, evaluate, package_selected
from run_cp2 import run, serving
from run_cp7a import load
from run_cp8a import ALL, BASE, FOLD, TRAIN, predict, train
from run_cp9 import source


def smoke(root, family, base, names, data):
    report = root/"smoke.json"
    if report.exists():
        return load(report)
    out = root/"smoke"
    cmd = [TRAIN, "train_wevis.py", "--family", family, "--data", FOLD, "--base", base,
           "--edge", "1280", "--cosine", "--smoke", "--smoke-images", "16", "--output", out]
    checkpointing = False
    if not (out/"training.json").exists() or load(out/"training.json")[-1].get("val_loss") is None:
        try:
            run(cmd)
        except subprocess.CalledProcessError:
            # A checkpointed attempt uses its own directory and preserves the first log.
            out = root/"smoke-checkpointed"
            run([*cmd[:-1], out, "--checkpointing"])
            checkpointing = True
    training = load(out/"training.json")[-1]
    budget = int(os.environ.get("CP12_MAX_TOKENS", "4096"))
    stop = ["<turn|>"] if family=="gemma" else ["<|im_end|>", "<|endoftext|>"]
    with serving(base, family, root/"smoke-server.log"):
        start = time.monotonic()
        def infer(n):
            return get_prediction(family,n,data[n],18571,budget,1.,stop,1280,False,False,False,20,family)
        with ThreadPoolExecutor(4) as pool:
            records = list(pool.map(infer,names[:16]))
        seconds = time.monotonic()-start
    result = dict(family=family, train=training, checkpointing=checkpointing,
                  inference_seconds=seconds, images_per_second=len(records)/seconds,
                  truncations=sum(r["finish_reason"]=="length" for r in records),
                  parse_errors=sum(bool(r["parse_error"]) for r in records), records=records)
    write_json(report,result)
    return result


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("family", choices=["qwen", "gemma"])
    args = cli.parse_args()
    family = args.family
    os.environ.update(WEVIS_PHASE3="1", CP12_CONTEXT="16384", WEVIS_FOLD_DATA=str(FOLD), CP12_FAMILY=family)
    qwen = Path("runs/cp12a")
    root = qwen if family=="qwen" else Path("runs/cp12b")
    root.mkdir(parents=True,exist_ok=True)
    base = BASE.parent/("qwen8-bf16" if family=="qwen" else "gemma26-bf16")
    names, data = heldout()
    targets = [_read_labels(data[n][3]) for n in names]
    feasibility = smoke(root, family, base, names, data)
    infer = load(Path("runs/cp7a/selected.json"))
    parents, weights = baseline("val", names)
    include_qwen = family=="gemma" and load(qwen/"selected.json")["passed"]
    if include_qwen:
        chosen = load(qwen/"selected.json")
        parents.append(source(qwen/chosen["name"]/"fold0","val",names,infer))
        weights.append(chosen["weight"])
    extra = ["--family", family] + (["--checkpointing"] if feasibility["checkpointing"] else [])
    def member(label, lr, full, images):
        path = root/label/("full" if full else "fold0")
        model = train(path, ALL if full else FOLD,base,epochs=4,cosine=True,
                      extra=[*extra,"--lr",str(lr)])
        split = "test" if full else "val"
        predict(path, model, split, infer)
        result = source(path,split,images,infer)
        if result[1]["token_limit_replies"]:
            raise ValueError(f"Incomplete JSON detections in {path}, see per-image records")
        return result
    trials = {}
    for label, lr in [("cosine4",1e-4), ("lower-lr",5e-5)]:
        candidate = member(label,lr,False,names)
        trials[label] = evaluate(root/label,parents,weights,candidate,names,targets,.39,
                                 .005 if family=="qwen" else .004)
        write_json(root/"ablation.json",trials)
        if trials[label]["passed"] or family=="gemma":
            break
    winner = max(trials,key=lambda k:(trials[k]["passed"],trials[k]["gain"]))
    chosen = trials[winner]
    write_json(root/"val-400.json",load(root/winner/"val-400.json"))
    write_json(root/"selected.json",dict(name=winner,weight=chosen["weight"],passed=chosen["passed"]))
    if chosen["passed"]:
        images = open_dataset(Path("data/Test1000"),640,labeled=False).names
        parents,weights = baseline("test",images)
        if include_qwen:
            prev = load(qwen/"selected.json")
            parents.append(source(qwen/prev["name"]/"full","test",images,infer))
            weights.append(prev["weight"])
        candidate = member(winner,1e-4 if winner=="cosine4" else 5e-5,True,images)
        package_selected(root,[*parents,candidate],[*weights,chosen["weight"]],images)


if __name__=="__main__":
    main()
