"""Export detections using a frozen Salience backbone and a competition checkpoint."""

import argparse
import json
from pathlib import Path

import torch

from train_salience_convnext import build_model, ensemble, predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pretrained", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--limit", type=int, help="Run a validation-only reload test")
    args = parser.parse_args()
    if args.output.exists() or (args.limit is not None and (args.split != "val" or args.limit < 1)):
        parser.error("Use a new output path and restrict limits to validation probes")

    model = build_model(args.pretrained)
    # The validation and submitted predictions use the upstream PyTorch fallback.
    from models.bricks import ms_deform_attn

    ms_deform_attn._C = None
    learned = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["model"]
    expected = {key for key in model.state_dict() if not key.startswith("backbone.")}
    if learned.keys() != expected:
        raise ValueError("The checkpoint must cover all non-backbone tensors exactly")
    model.load_state_dict(learned, strict=False)
    device = torch.device("cuda:0")
    paths = ensemble.files(args.split)
    if len(paths) != (400 if args.split == "val" else 1000):
        raise ValueError("Unexpected split size")
    paths = paths[:args.limit]
    rows = predict(model.to(device), device, paths, progress=True)
    if rows.keys() != {path.stem for path in paths}:
        raise ValueError("Salience prediction names do not match the requested images")
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(rows, handle, separators=(",", ":"))


if __name__ == "__main__":
    main()
