"""Export single-split predictions or both CP20 Fold 0 module caches."""
import argparse
from pathlib import Path

import torch
from torch import nn
from cp17_detector import Samples, build, predict, save, write_cache, module_meta, yolo_size
from train_cp17a import metrics


class LegacySensor(nn.Conv2d):
    def forward(self, centered):
        return super().forward((centered+1)*.5)


def load_detector(checkpoint, family, device):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state.get("family", "a") != family:
        raise ValueError("Wrong checkpoint family")
    if family == "b":
        from cp17_yolo import build as builder
    else:
        builder = build
    model, _ = builder(state["rgb_only"])
    weights = state["ema"] if "ema" in state else state["model"]
    if family == "a" and "sensor.weight" in weights:
        model.sensor = LegacySensor(3, 3, 1, bias=False)
    model.load_state_dict(weights)
    return model.to(device).eval(), state


def run(args, family):
    model, state = load_detector(args.checkpoint, family, args.device)
    if family == "b" and getattr(args, "zero_sensor", False):
        model.rgb_only = True
    if args.module_dir and state["fold"] != 0:
        raise ValueError("CP20 module export requires a Fold 0 checkpoint")
    for split in (["val", "test"] if args.module_dir else [args.split]):
        samples = Samples(split, state["fold"])
        path = (args.module_dir / ("fold0_val.json" if split == "val" else "test1000.json")
                if args.module_dir else args.output)
        cache = predict(model, samples, args.sizes, args.flip, args.device, args.sahi, args.iou_thr, args.bf16)
        write_cache(path, cache, samples)
        if split == "val":
            result = metrics(cache, samples)
            save(path.with_suffix(".metrics.json"), result)
            print(result)
    if args.module_dir:
        save(args.module_dir/"meta.json", module_meta(family, model.rgb_only, args.sahi))


def main(family="a"):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--checkpoint", type=Path, required=True)
    cli.add_argument("--split", choices=("val", "test"), default="val")
    if family == "b":
        cli.add_argument("--zero-sensor", action="store_true", help="Bypass the IR/depth residual")
    cli.add_argument("--sizes", type=yolo_size if family == "b" else int, nargs="+", default=[1152, 1280, 1344])
    cli.add_argument("--flip", action=argparse.BooleanOptionalAction, default=True)
    cli.add_argument("--bf16", action="store_true")
    cli.add_argument("--sahi", action="store_true")
    cli.add_argument("--iou-thr", type=float, default=.65)
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    dest = cli.add_mutually_exclusive_group(required=True)
    dest.add_argument("--output", type=Path)
    dest.add_argument("--module-dir", type=Path)
    args = cli.parse_args()
    if args.device == "cuda":
        from phase4_gpu import idle_gpu
        with idle_gpu():
            run(args, family)
    else:
        run(args, family)


if __name__ == "__main__":
    main()
