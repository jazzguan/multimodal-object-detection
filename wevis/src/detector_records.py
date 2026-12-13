"""Export the existing mixed detector's predictions on one explicitly selected split."""
import argparse
import time
from itertools import islice
from pathlib import Path

import torch

from compare_vlm import heldout, write_json
from main import infer_dataset, inference_loader, load_model


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--split", choices=["train","val","test"], required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--weights",type=Path,default=Path("runs/quality-balanced/best.pt"))
    cli.add_argument("--mirror",type=Path,default=Path("runs/detector/best.pt"))
    args=cli.parse_args()
    args.device=torch.device("cuda")
    args.batch_size=8
    args.workers=2
    names=None
    if args.split=="test":
        args.data=Path("data/Test1000")
    else:
        args.data=Path("data/Train2000")
        val,data=heldout()
        names=val if args.split=="val" else sorted(set(data)-set(val))
    model,meta=load_model(args)
    mirror,_=load_model(args,args.mirror)
    loader=inference_loader(args,meta["image_size"],names)
    boxes={}
    stream=iter(infer_dataset(model,loader,args.device,meta["conf"],meta["iou"],mirror))
    timings={}
    while True:
        start=time.monotonic()
        batch=list(islice(stream,args.batch_size))
        if not batch:
            break
        duration=(time.monotonic()-start)/len(batch)
        for pred,_,info in batch:
            boxes[info["name"]]=pred.tolist()
            timings[info["name"]]=duration
    if len(boxes)!={"train":1600,"val":400,"test":1000}[args.split]:
        raise ValueError("Incomplete mixed-detector inference")
    write_json(args.output.with_suffix(".timing.json"),timings)
    write_json(args.output,boxes)


if __name__=="__main__":
    main()
