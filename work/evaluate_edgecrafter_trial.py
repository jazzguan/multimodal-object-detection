"""Score EdgeCrafter and fixed-slot fusions against the contest holdout."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from PIL import Image
import torch
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ensemble
from goal_candidate import SLOT_MODES, evaluate_slot_replacements


def predict(args, split, *, modality="visible"):
    upstream = args.upstream.resolve(strict=True)
    if not (upstream / "engine").is_dir():
        upstream = (upstream / "ecdetseg").resolve(strict=True)
    sys.path.insert(0, str(upstream))
    from engine.core import YAMLConfig

    config = YAMLConfig(str(args.config.resolve(strict=True)))
    model = config.model
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["ema"]["module"] if checkpoint.get("ema") else checkpoint["model"])
    device = torch.device(args.device)
    model.to(device).eval()
    processor = config.postprocessor.to(device).eval()
    resize = transforms.Compose([
        transforms.Resize(config.yaml_cfg["eval_spatial_size"]),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    predictions = {}
    times = []
    paths = ensemble.files(split)
    if modality != "visible":
        paths = [path.parent.with_name(modality) / path.name for path in paths]
    if args.limit is not None:
        paths = paths[:args.limit]
    scale = torch.ones((1, 2), device=device)
    with torch.inference_mode():
        for index, path in enumerate(paths, start=1):
            with Image.open(path) as image:
                pixels = resize(image.convert("RGB")).unsqueeze(0).to(device)
            synchronize()
            started = perf_counter()
            result = processor(model(pixels), scale)[0]
            synchronize()
            if index > min(20, len(paths) // 5):
                times.append(1000 * (perf_counter() - started))
            coords = result["boxes"][:100].clamp(0, 1).cpu().tolist()
            labels = result["labels"][:100].cpu().tolist()
            confidence = result["scores"][:100].cpu().tolist()
            predictions[path.stem] = [[label, *box, conf] for label, box, conf in zip(labels, coords, confidence)
                                      if conf >= 0.001 and box[0] < box[2] and box[1] < box[3]]
            if index % 100 == 0:
                print(f"{upstream.name}: {index}/{len(paths)}", flush=True)
    peak = torch.cuda.max_memory_allocated(device) // 2**20 if device.type == "cuda" else None
    print(f"Inference + postprocess median={np.median(times):.2f} ms p95={np.percentile(times, 95):.2f} ms "
          f"peak_allocated_MiB={peak}", flush=True)
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--reference-11m", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--replace", choices=("fr768", "p2_960"))
    parser.add_argument("--mode", choices=SLOT_MODES)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output and (not args.replace or not args.mode or args.limit is not None or args.output.name != "results.zip"):
        parser.error("Test packaging requires an explicit slot and mode, no limit, and filename results.zip")
    if args.output and args.output.exists():
        parser.error("The output already exists")
    if args.limit is not None and args.limit < 1:
        parser.error("The image limit must be positive")

    split = "test" if args.output else "val"
    candidate = predict(args, split)
    if args.limit is not None:
        print(f"Validated predictions for {len(candidate)} images", flush=True)
        return

    evaluate_slot_replacements(args, split, candidate)


if __name__ == "__main__":
    main()
