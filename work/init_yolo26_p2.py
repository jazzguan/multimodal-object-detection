"""Add a P2 prediction branch to the existing seven-channel YOLO26m model."""

from __future__ import annotations

import argparse
from copy import deepcopy
from math import log
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from competition import NAMES
from ultralytics.nn.tasks import DetectionModel


def add_p2(source):
    config = deepcopy(source.yaml)
    if config.get("channels") != 7 or source.stride.tolist() != [8, 16, 32] or not source.end2end:
        raise ValueError("Expected the seven-channel end-to-end P3-P5 YOLO26m")
    if config.get("scale") != "m" or len(config["backbone"]) != 11:
        raise ValueError("Unexpected YOLO26m architecture")
    inputs, repeats, detect, options = config["head"].pop()
    if inputs != [16, 19, 22] or detect != "Detect":
        raise ValueError("Unexpected YOLO26m prediction inputs")
    p2 = len(config["backbone"]) + len(config["head"]) + 2
    config["head"].extend([
        [inputs[0], 1, "nn.Upsample", [None, 2, "nearest"]],
        [[-1, 2], 1, "Concat", [1]],
        [-1, 2, "C3k2", [256, True]],
        [[p2, *inputs], repeats, detect, options],
    ])
    target = DetectionModel(config, ch=7, nc=len(NAMES), verbose=False)
    target.names = source.names.copy()
    for source_layer, target_layer in zip(source.model[:-1], target.model[:-1]):
        target_layer.load_state_dict(source_layer.state_dict())

    source_head = source.model[-1]
    target_head = target.model[-1]
    for component in ("cv2", "cv3", "one2one_cv2", "one2one_cv3"):
        source_branches = getattr(source_head, component)
        target_branches = getattr(target_head, component)
        for source_branch, target_branch in zip(source_branches, target_branches[1:]):
            target_branch.load_state_dict(source_branch.state_dict())
        target_branches[0].load_state_dict(source_branches[0].state_dict())
        if component.endswith("cv3"):
            with torch.no_grad():
                # P2 has four times as many locations as P3 on the same image.
                target_branches[0][-1].bias.sub_(log(4))
    return target


def verify_shared_predictions(source, target):
    """Compare raw P3-P5 outputs before top-k selection admits any P2 boxes."""
    source.eval()
    target.eval()
    if target.stride.tolist() != [4, 8, 16, 32]:
        raise ValueError(f"Unexpected P2 model strides: {target.stride}")
    with torch.inference_mode():
        sample = torch.rand(1, 7, 256, 256)
        _, reference = source(sample)
        _, candidate = target(sample)
        for branch in ("one2many", "one2one"):
            for tensor in ("boxes", "scores"):
                expected = reference[branch][tensor]
                actual = candidate[branch][tensor][..., -expected.shape[-1]:]
                torch.testing.assert_close(actual, expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)

    torch.set_num_threads(2)
    torch.manual_seed(456)
    checkpoint = torch.load(args.source, map_location="cpu", weights_only=False)
    source = (checkpoint.get("ema") or checkpoint["model"]).float()
    target = add_p2(source)
    verify_shared_predictions(source, target)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    train_args = {**(checkpoint.get("train_args") or {}), "task": "detect"}
    torch.save({"model": target.half(), "ema": None, "epoch": -1, "train_args": train_args}, args.output)
    print(f"P2-P5 strides {target.stride.tolist()}, identical P3-P5 raw predictions; saved {args.output}")


if __name__ == "__main__":
    main()
