"""Use one DEIMv2 inference for the P2 medium/large and fr768 small slots."""

import argparse
from pathlib import Path
from types import SimpleNamespace

from evaluate_edgecrafter_trial import predict
from goal_candidate import evaluate_slot_replacements


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--reference-11m", type=Path, required=True)
    parser.add_argument("--yolo26m-replacement", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    output = parser.add_mutually_exclusive_group(required=True)
    output.add_argument("--output", type=Path)
    output.add_argument("--val-predictions", type=Path)
    args = parser.parse_args()
    if args.output and args.output.name != "results.zip":
        parser.error("The contest archive must be named results.zip")
    if (args.output or args.val_predictions).exists():
        parser.error("The output already exists")

    args.replace, args.mode = "fr768", "small-swap"
    split = "test" if args.output else "val"
    native = predict(SimpleNamespace(
        upstream=Path(__file__).resolve().parent / "external" / "DEIMv2",
        checkpoint=args.checkpoint, config=args.config, device=args.device, limit=None,
    ), split)
    evaluate_slot_replacements(
        args, split, native, (native, "large-swap"), args.val_predictions,
        args.yolo26m_replacement, "swap",
    )


if __name__ == "__main__":
    main()
