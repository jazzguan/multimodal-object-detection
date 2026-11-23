"""Evaluate a newly trained checkpoint, fuse it into the 7-member baseline, and
optionally build a submission zip when the local validation score improves.

The baseline seven members reproduce the current best official 0.529 package:
  y11s@960, y11s@1152, y26s@960, y26s@1152, faster-rcnn@768, p2@960(w0.7), 26m@960
Local (unified protocol) score of that package is 0.50297 at IoU 0.75.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

import ensemble
from competition import NAMES, WORK

BASE_MEMBERS = [
    ("y11s960", WORK / "runs/rgbdt-s-960-v1/weights/best.pt", 960, 1.0, False),
    ("y11s1152", WORK / "runs/rgbdt-s-960-v1/weights/best.pt", 1152, 1.0, False),
    ("y26s960", WORK / "runs/rgbdt-yolo26s-960-v1/weights/best.pt", 960, 1.0, False),
    ("y26s1152", WORK / "runs/rgbdt-yolo26s-960-v1/weights/best.pt", 1152, 1.0, False),
    ("fr768", WORK / "runs/rgbdt-faster-rcnn-768-pilot/weights/best.pt", 768, 1.0, True),
    ("p2_960", WORK / "checkpoints/cloud-p2-960-v1-best84.pt", 960, 0.7, False),
    ("26m960", WORK / "checkpoints/cloud-yolo26m-960-v1-best.pt", 960, 1.0, False),
]
BASE_VAL = 0.50297


def scaled(preds, weight):
    if weight == 1.0:
        return preds
    return {n: [[*r[:5], r[5] * weight] for r in rows] for n, rows in preds.items()}


def load_members(split: str, device: str):
    preds = {}
    for tag, path, imgsz, weight, fr in BASE_MEMBERS:
        preds[tag] = (scaled(ensemble.predictions(path, split, imgsz, device, faster_rcnn=fr), weight), imgsz)
    return preds


def evaluate(items, truth, iou):
    models = [p for p, _ in items]
    ap, cls = ensemble.average_precision(ensemble.fuse(models, iou), truth)
    return ap, cls


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", type=Path, required=True)
    ap.add_argument("--cand-imgsz", type=int, default=1152)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--device", default="0")
    ap.add_argument("--iou", type=float, default=0.75)
    ap.add_argument("--test", action="store_true", help="build a submission zip when val improves")
    ap.add_argument("--min-gain", type=float, default=0.002)
    ap.add_argument("--weights", type=float, nargs="+", default=[1.0, 0.9, 0.7])
    args = ap.parse_args()

    if not args.candidate.exists():
        raise SystemExit(f"missing candidate: {args.candidate}")

    print(f"== stage 1: val predictions for {len(BASE_MEMBERS)} base members", flush=True)
    base = load_members("val", args.device)
    truth = ensemble.labels()

    print(f"== stage 2: candidate {args.candidate.name} @ {args.cand_imgsz}", flush=True)
    cand = ensemble.predictions(args.candidate, "val", args.cand_imgsz, args.device)
    single_ap, single_cls = ensemble.average_precision(cand, truth)
    print(f"single {args.tag}: {single_ap:.5f}", flush=True)

    reference = evaluate(list(base.values()), truth, args.iou)[0]
    print(f"base seven @iou{args.iou}: {reference:.5f}", flush=True)

    best = {"score": reference, "weight": 0.0, "iou": args.iou, "mode": "base"}
    rows = []
    for weight in args.weights:
        for iou in sorted({args.iou, 0.70, 0.78}):
            items = list(base.values()) + [(scaled(cand, weight), args.cand_imgsz)]
            score, cls = evaluate(items, truth, iou)
            rows.append({"weight": weight, "iou": iou, "val": score})
            print(f"  +{args.tag}@{weight} iou{iou}: {score:.5f}", flush=True)
            if score > best["score"]:
                best = {"score": score, "weight": weight, "iou": iou, "mode": "plus"}

    print(f"best config: {json.dumps(best)}", flush=True)
    summary = {
        "tag": args.tag,
        "candidate": str(args.candidate),
        "cand_imgsz": args.cand_imgsz,
        "single_val": single_ap,
        "single_classes": {n: float(round(v, 4)) for n, v in zip(NAMES, single_cls)},
        "base_val": reference,
        "grid": rows,
        "best": best,
        "gain": best["score"] - reference,
    }
    out_dir = WORK / "auto"
    out_dir.mkdir(exist_ok=True)
    (out_dir / f"{args.tag}-val.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    with (out_dir / "history.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(summary, ensure_ascii=False) + "\n")

    if not args.test:
        print("skip test packaging (no --test)", flush=True)
        return
    if best["mode"] == "base" or summary["gain"] < args.min_gain:
        print(f"no packaging: gain {summary['gain']:.5f} < {args.min_gain}", flush=True)
        return

    print("== stage 3: test predictions + packaging", flush=True)
    test_base = load_members("test", args.device)
    test_cand = ensemble.predictions(args.candidate, "test", args.cand_imgsz, args.device)
    items = list(test_base.values()) + [(scaled(test_cand, best["weight"]), args.cand_imgsz)]
    models = [p for p, _ in items]
    fused = ensemble.fuse(models, best["iou"])
    score_tag = f"{best['score']:.5f}".replace(".", "")
    target = WORK / "candidates" / f"auto-{args.tag}-{score_tag}" / "results.zip"
    target.parent.mkdir(parents=True, exist_ok=True)
    ensemble.write_zip(fused, target)
    summary["submission"] = str(target)
    (out_dir / f"{args.tag}-val.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"SUBMISSION_CANDIDATE {target}", flush=True)


if __name__ == "__main__":
    main()
