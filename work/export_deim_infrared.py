"""Export DEIMv2 predictions for one aligned image modality."""

import argparse
import json
from pathlib import Path

from evaluate_edgecrafter_trial import predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--modality", choices=("infrared", "visible"), default="infrared")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("The output already exists")
    args.upstream = Path(__file__).resolve().parent / "external" / "DEIMv2"
    args.device = "cuda:0"
    args.limit = None
    rows = predict(args, args.split, modality=args.modality)
    expected = 400 if args.split == "val" else 1000
    if len(rows) != expected:
        raise ValueError(f"Expected {expected} {args.modality} images, got {len(rows)}")
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(rows, handle, separators=(",", ":"))


if __name__ == "__main__":
    main()
