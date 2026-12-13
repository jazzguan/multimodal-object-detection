"""Collect pure SFT model views from frozen weights into the CP11 cache."""
import argparse
import os
import subprocess
from contextlib import ExitStack
from pathlib import Path

from compare_vlm import heldout
from main import open_dataset
from run_cp7a import Inference
from run_cp8a import FOLD

def weights(model, split):
    if model == "gray":
        stage = "epochs4" if split == "val" else "full"
        return Path("runs/cp8a") / stage / "training/merged"
    stage = "fold0" if split == "val" else "full"
    return Path("runs/cp9") / model / stage / "training/merged"

def collect(model, split):
    os.environ["WEVIS_FOLD_DATA"] = str(FOLD)
    names = heldout()[0] if split == "val" else open_dataset(Path("data/Test1000"),640,labeled=False).names
    occupied = subprocess.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader"],text=True)
    if occupied.strip():
        raise RuntimeError("GPU occupied: " + occupied)
    with ExitStack() as stack:
        inference = Inference(weights(model, split), "cp11-" + model, split, names, stack)
        for view, edge in (("normal",1280), ("mirror",1280), ("scale",1080)):
            inference.view(Path("runs/cp11a/sft") / model / split / view, 1.08, edge=edge,
                           mirror=view=="mirror", posterior=True, color=model=="pseudocolor")

if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("split", choices=["val","test"])
    cli.add_argument("models", nargs="+", choices=["gray","pseudocolor","wevis4"])
    args = cli.parse_args()
    for model in args.models:
        collect(model, args.split)
