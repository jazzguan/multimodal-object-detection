"""Re-fuse already-cached CP9 Test1000 views on DGX using nested IoU=0.65 (instead of 0.55)."""
import argparse
from pathlib import Path

from ensemble_wevis import fuse
from main import open_dataset
from run_cp7a import cached, load, rows
from submission_zip import package


def load_views(root: Path, names: list[str], infer: dict):
    views = [cached(root / v, "test", names) for v in ("normal", "mirror", "scale")]
    return [[rows(r, infer["expected"], infer["presence"]) for r in view] for view in views]


def refuse_nested(models, weights, names, inner_thr=0.65, outer_thr=0.65):
    per_model = [
        [fuse([views[v][i] for v in range(len(views))], [[1.0] * 12] * len(views), inner_thr)
         for i in range(len(names))]
        for views in models
    ]
    return [
        fuse([per_model[m][i] for m in range(len(models))], [[w] * 12 for w in weights], outer_thr)
        for i in range(len(names))
    ]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gray-root", type=Path, required=True, help="e.g. runs/cp8b or runs/cp8a")
    cli.add_argument("--pseudo-root", type=Path, default=Path("runs/cp9/pseudocolor/full"))
    cli.add_argument("--wevis4-root", type=Path, default=Path("runs/cp9/wevis4/full"))
    cli.add_argument("--inner-thr", type=float, default=0.65)
    cli.add_argument("--outer-thr", type=float, default=0.65)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()

    infer = load(Path("runs/cp7a/selected.json"))
    names = open_dataset(Path("data/Test1000"), 640, labeled=False).names
    models = [
        load_views(args.gray_root, names, infer),
        load_views(args.pseudo_root, names, infer),
        load_views(args.wevis4_root, names, infer),
    ]
    boxes = refuse_nested(models, [1.0, 0.5, 1.0], names, args.inner_thr, args.outer_thr)
    records = [dict(name=n, predictions=p, ranking_scores=[b[5] for b in p], parse_error=None)
               for n, p in zip(names, boxes, strict=True)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    package(names, records, args.output)
    print(f"Wrote {args.output}: {args.output.stat().st_size} bytes, mean_boxes={sum(map(len, boxes))/len(boxes):.3f}")


if __name__ == "__main__":
    main()
