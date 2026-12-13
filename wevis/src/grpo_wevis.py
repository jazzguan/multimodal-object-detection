"""Sample from a frozen rollout policy and update its attention LoRA with clipped GRPO."""
import argparse
import json
import random
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from augment_wevis import pseudocolor
from compare_vlm import PROMPT, write_json
from run_cp2 import evaluate, read_result, run, serving
from vision_pilot import encode_images, load_views


def sample(row,alias,config,g,seed):
    from detection_reward import reward
    views=load_views(row["images"],config["edge"])
    if config.get("pseudocolor"):
        views=pseudocolor(views)
    content=[*encode_images(views),{"type":"text","text":PROMPT}]
    payload=dict(model=alias,n=g,seed=seed,temperature=1.0,top_p=1.0,top_k=-1,max_tokens=768,
                 skip_special_tokens=False,spaces_between_special_tokens=False,return_token_ids=True,
                 messages=[dict(role="user",content=content)],chat_template_kwargs=dict(enable_thinking=False))
    req=urllib.request.Request("http://127.0.0.1:18571/v1/chat/completions",
                               data=json.dumps(payload).encode(),headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(req,timeout=1200) as res:
        choices=json.load(res)["choices"]
    from data import _read_labels
    path=Path(row["images"][0])
    truth=_read_labels(path.parent.parent/"labels"/(path.stem+".txt")).numpy()
    candidates=[]
    for c in choices:
        raw=c["message"]["content"].removesuffix("<|im_end|>")
        score,stats=reward(raw,truth,recall_friendly=config.get("recall_friendly",False))
        if c["finish_reason"]=="length":
            score-=0.15
        ids=c["token_ids"]
        if not ids:
            raise ValueError("The local server did not return generated token IDs")
        candidates.append(dict(ids=ids,reward=score,stats=stats))
    if len(candidates)!=g:
        raise ValueError("Incomplete GRPO group")
    return dict(name=row["name"],candidates=candidates)


def token_scores(model,prompt,ids):
    seq=torch.tensor([ids],device="cuda")
    batch=dict(prompt)
    batch["input_ids"]=torch.cat((prompt["input_ids"],seq),dim=1)
    batch["attention_mask"]=torch.ones_like(batch["input_ids"])
    if "mm_token_type_ids" in batch:
        batch["mm_token_type_ids"]=torch.cat((prompt["mm_token_type_ids"],torch.zeros_like(seq)),dim=1)
    logits=model(**batch,use_cache=False,logits_to_keep=len(ids)+1).logits[:,:-1].float()
    return logits.gather(-1,seq.unsqueeze(-1)).squeeze(-1)-logits.logsumexp(dim=-1)


def validation_precision(result, cutoff=.25):
    from compare_vlm import heldout
    from data import _read_labels
    from metrics import _match

    names, dataset = heldout()
    outcomes = []
    boxes_per_image = []
    gt_count = 0
    for name in names:
        path = Path(result["output"])/"val"/"samples"/(name+".json")
        record = json.loads(path.read_text())
        rows = [box[:5]+[score] for box,score in zip(record["predictions"],record["ranking_scores"],strict=True)]
        pred = np.asarray(sorted(rows,key=lambda box:-box[-1])[:100]).reshape(-1,6)
        gt = _read_labels(dataset[name][3]).double().numpy()
        gt_count += len(gt)
        boxes_per_image.append(len(pred))
        for cls in np.unique(pred[:,0]):
            boxes = pred[pred[:,0]==cls]
            hit75 = _match(boxes,gt[gt[:,0]==cls])[:,5]
            outcomes.extend(zip(boxes[:,5],hit75,strict=True))
    outcomes.sort(key=lambda entry:-entry[0])
    selected = [hit for score,hit in outcomes if score>=cutoff]
    true_positives = int(sum(selected))
    top = outcomes[:len(names)]
    top_tp = int(sum(hit for _,hit in top))
    return dict(score_cutoff=cutoff,iou=.75,predicted=len(selected),true_positives=true_positives,
                precision=true_positives/max(1,len(selected)),recall=true_positives/max(1,gt_count),
                fixed_budget=len(names),budget_predictions=len(top),budget_tp=top_tp,
                budget_precision=top_tp/max(1,len(top)),total_predictions=len(outcomes),
                empty_images=boxes_per_image.count(0),boxes_p50=float(np.median(boxes_per_image)),
                boxes_p95=float(np.percentile(boxes_per_image,95)))


def update(args,model_path,config,groups,data,out):
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    from train_wevis import attach, prepare
    torch.manual_seed(42)
    processor=AutoProcessor.from_pretrained(model_path,local_files_only=True)
    model=Qwen3VLForConditionalGeneration.from_pretrained(model_path,local_files_only=True,
                   dtype=torch.bfloat16,attn_implementation="sdpa").to("cuda").eval()
    patches=attach(model,8)
    model.model.visual.requires_grad_(False)
    params=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=1e-5)
    history=[]
    for group in groups:
        candidates=group["candidates"]
        row=data[group["name"]]
        batch,target=prepare(processor,row,config["edge"],color=config.get("pseudocolor",False))
        for field in ("input_ids","attention_mask","mm_token_type_ids"):
            if field in batch:
                batch[field]=batch[field][:,:-target.size(1)]
        rewards=np.array([c["reward"] for c in candidates])
        advantage=(rewards-rewards.mean())/(rewards.std()+1e-6)
        if rewards.std()>1e-6:
            for c,adv in zip(candidates,advantage,strict=True):
                with torch.no_grad(),torch.autocast("cuda",dtype=torch.bfloat16):
                    for _,_,layer in patches:
                        layer.scale=0.
                    old=token_scores(model,batch,c["ids"])
                    for _,_,layer in patches:
                        layer.scale=2.
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    logp=token_scores(model,batch,c["ids"])
                diff=(logp-old).clamp(-15,15)
                ratio=diff.exp()
                surrogate=torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv)
                kl=torch.exp(-diff)+diff-1
                ((-surrogate+.04*kl).mean()/len(candidates)).backward()
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
            opt.zero_grad(set_to_none=True)
        history.append(dict(name=row["name"],mean_reward=float(rewards.mean()),std_reward=float(rewards.std()),
                            boxes=[c["stats"]["boxes"] for c in candidates],
                            precision75=[c["stats"]["precision75"] for c in candidates]))
        write_json(out/"reward-curve.json",history)
    for parent,name,layer in patches:
        setattr(parent,name,layer.merge())
    model.save_pretrained(out/"merged")
    processor.save_pretrained(out/"merged")


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--output",type=Path,default=Path("runs/cp4"))
    cli.add_argument("--train-python",default=str(Path.home()/"models/deployment/venv/bin/python"))
    cli.add_argument("--eval-python",default=str(Path.home()/"kaggle/.venv/bin/python"))
    cli.add_argument("--update",type=Path,help="Update one already sampled round")
    cli.add_argument("--parent",type=Path,help="Fold-specific SFT result")
    cli.add_argument("--data",type=Path,default=Path("runs/sft-data"))
    cli.add_argument("--rounds",type=int,choices=[1,2,3],default=3)
    args=cli.parse_args()
    data={r["name"]:r for r in json.loads((args.data/"train.json").read_text())}
    if len(data)!=1600:
        raise ValueError("Expected the fixed 1600 training triplets")
    if args.update:
        job=json.loads((args.update/"rollout.json").read_text())
        update(args,job["parent"],job["config"],job["groups"],data,args.update)
        return
    parent=json.loads(args.parent.read_text()) if args.parent else json.loads(Path("runs/cp3/ablation.json").read_text())["best"]
    config=parent["config"]
    if "output" in parent:
        write_json(args.output/"sft-precision.json",validation_precision(parent))
    trials=[]
    names=random.Random(42).sample(sorted(data),192)
    for idx in range(args.rounds):
        out=args.output/f"grpo{idx+1}"
        out.mkdir(parents=True,exist_ok=True)
        if not (out/"rollout.json").exists():
            with serving(parent["weights"],parent["model"],out/"rollout-server.log"),ThreadPoolExecutor(4) as pool:
                tasks=[pool.submit(sample,data[n],parent["model"],config,4,42+i+64*idx)
                       for i,n in enumerate(names[64*idx:64*(idx+1)])]
                groups=[task.result() for task in tasks]
            write_json(out/"rollout.json",dict(parent=parent["weights"],config=config,groups=groups))
        if not (out/"merged/config.json").exists():
            run([args.train_python,__file__,"--update",out,"--data",args.data])
        if not (out/"val-400.json").exists():
            evaluate(args,out/"merged",out.name,config,out,"val")
        parent=read_result(out,out/"merged",config)
        parent["validation_precision75"]=validation_precision(parent)
        trials.append(parent)
        write_json(args.output/"validation-curve.json",trials)
    best=trials[-1] if args.parent else max(trials,key=lambda t:t["metrics"]["map50_95"])
    write_json(args.output/"best.json",best)
    out=Path(best["output"])
    if not args.parent and not (out/"results.zip").exists():
        evaluate(args,best["weights"],best["model"],config,out,"test")


if __name__=="__main__":
    main()
