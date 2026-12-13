"""Rescore saved Fold 0 EMA checkpoints with the single-view decoder."""
from pathlib import Path
import shutil

import torch

from cp17_detector import ROOT, Samples, build, predict, save, write_cache
from infer_cp17a import LegacySensor
from phase4_gpu import idle_gpu
from train_cp17a import metrics

TRAIN = ROOT / "runs/cp17a-fold0-tri"
OUT = ROOT / "runs/cp17a"


def main():
    val = Samples("val", 0)
    if len(val) != 400:
        raise ValueError("Expected Fold 0 validation set")
    model, _ = build(False)
    trials = {}
    precision = {}
    best_score = -1
    for epoch in range(14, 21):
        state = torch.load(TRAIN / f"epoch-{epoch}.pt", map_location="cpu", weights_only=True)
        if state["epoch"] != epoch or state["fold"] != 0 or state["rgb_only"]:
            raise ValueError("Unexpected checkpoint metadata")
        if epoch == 14 and "sensor.weight" in state["ema"]:
            model.sensor = LegacySensor(3, 3, 1, bias=False)
        model.load_state_dict(state["ema"])
        model.cuda()
        if epoch == 14:
            subset = val[::8]
            for key in ("fp32", "bf16"):
                rows = predict(model, subset, [1280], False, "cuda", bf16=key == "bf16")
                precision[key] = metrics(rows, subset)["map50_95"]
            bf16 = abs(precision["bf16"] - precision["fp32"]) < .0005
            print("precision", precision, "use_bf16", bf16, flush=True)
        rows = predict(model, val, [1280], False, "cuda", bf16=bf16)
        score = metrics(rows, val)
        trials[epoch] = score
        print(epoch, score["map50"], score["map75"], score["map50_95"], flush=True)
        if score["map50_95"] > best_score:
            best_score = score["map50_95"]
            best_epoch = epoch
            write_cache(OUT / "val-single_1280.json", rows, val)
    temporary = TRAIN / "best.rescore.tmp"
    shutil.copyfile(TRAIN / f"epoch-{best_epoch}.pt", temporary)
    temporary.replace(TRAIN / "best.pt")
    save(OUT / "epoch-rescore.json", dict(true_best_epoch=best_epoch, trials=trials,
         bf16=bf16, precision_sample=precision, sample_count=len(subset)))


if __name__ == "__main__":
    with idle_gpu():
        main()
