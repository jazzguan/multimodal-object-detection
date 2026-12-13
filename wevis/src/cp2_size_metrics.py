"""Measure CP2 small-object AP in source pixels and rare-class AP on the fixed holdout."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from metrics import _corners


IOU = np.arange(50, 100, 5)/100
RECALL = np.arange(101)/100
RARE = (11, 7, 1, 10, 9)


def match_area(pred, gt, pixels, *, inclusive=False):
    # COCO area-range convention: prioritize eligible GTs. A detection matched
    # to an excluded GT, or an unmatched out-of-range detection, contributes no FP.
    within = np.less_equal if inclusive else np.less
    small_gt = within(gt[:, 3]*gt[:, 4]*pixels, 32**2)
    small_pred = within(pred[:, 3]*pred[:, 4]*pixels, 32**2)
    hits = np.zeros((len(pred), len(IOU)), dtype=bool)
    keep = np.broadcast_to(small_pred[:, None], hits.shape).copy()
    used = np.zeros((len(IOU), len(gt)), dtype=bool)
    corners = _corners(gt)
    area = gt[:, 3]*gt[:, 4]
    for i, box in enumerate(_corners(pred)):
        widths = np.minimum(box[2:], corners[:, 2:])-np.maximum(box[:2], corners[:, :2])
        intersection = np.maximum(0, widths).prod(axis=1)
        overlaps = intersection/(area + np.prod(box[2:]-box[:2]) - intersection)
        for j, threshold in enumerate(IOU):
            available = (overlaps >= threshold) & ~used[j]
            candidates = np.flatnonzero(available & small_gt)
            if not candidates.size:
                candidates = np.flatnonzero(available)
            if candidates.size:
                k = candidates[overlaps[candidates].argmax()]
                used[j, k] = True
                hits[i, j] = keep[i, j] = small_gt[k]
    return small_gt.sum(), hits, keep


def small_ap(folder, names, annotations):
    from data import CLASS_NAMES
    counts = np.zeros(len(CLASS_NAMES), dtype=int)
    rows = [[] for _ in CLASS_NAMES]
    for name in names:
        record = json.loads((folder/"val"/"samples"/(name+".json")).read_text())
        ranked = [b[:5]+[s] for b,s in zip(record["predictions"],record["ranking_scores"],strict=True)]
        pred = np.asarray(sorted(ranked,key=lambda x:-x[5])[:100],dtype=float).reshape(-1,6)
        gt, pixels = annotations[name]
        for cls in np.union1d(pred[:,0], gt[:,0]).astype(int):
            boxes = pred[pred[:,0]==cls]
            count, hits, keep = match_area(boxes,gt[gt[:,0]==cls],pixels)
            counts[cls] += count
            if len(boxes):
                rows[cls].append((boxes[:,5],hits,keep))
    by_class = {}
    for cls in np.flatnonzero(counts):
        ap = np.zeros(len(IOU))
        if rows[cls]:
            scores, hits, keep = (np.concatenate(v) for v in zip(*rows[cls],strict=True))
            order = np.argsort(-scores,kind="stable")
            for j in range(len(IOU)):
                selected = order[keep[order,j]]
                tp = hits[selected,j].cumsum()
                if tp.size:
                    precision = np.maximum.accumulate((tp/np.arange(1,len(tp)+1))[::-1])[::-1]
                    idx = (tp/counts[cls]).searchsorted(RECALL)
                    ap[j] = precision[idx[idx<len(tp)]].sum()/len(RECALL)
        by_class[CLASS_NAMES[cls]] = dict(gt=int(counts[cls]),ap=float(ap.mean()))
    return dict(gt=int(counts.sum()),map50_95=float(np.mean([r["ap"] for r in by_class.values()])),
                per_class=by_class)


def main():
    from compare_vlm import heldout, write_json
    from data import _read_labels, CLASS_NAMES
    cli=argparse.ArgumentParser()
    cli.add_argument("--ablation",type=Path,default=Path("runs/cp2/ablation.json"))
    cli.add_argument("--output",type=Path,default=Path("runs/cp2/size-analysis.json"))
    args=cli.parse_args()
    names,data=heldout()
    annotations={}
    for n in names:
        with Image.open(data[n][0]) as im:
            annotations[n]=(_read_labels(data[n][3]).double().numpy(),im.width*im.height)
    experiments=[]
    for entry in json.loads(args.ablation.read_text())["trials"]:
        output=Path(entry["output"])
        small=small_ap(output,names,annotations)
        validation=json.loads((output/"val-400.json").read_text())
        training=json.loads((Path(entry["weights"]).parent/"training.json").read_text())[-1]
        rare={CLASS_NAMES[i]:entry["metrics"]["per_class"][str(i)]["ap"] for i in RARE}
        experiments.append(dict(model=entry["model"],small=small,rare=rare,
                                rare_mean_ap=float(np.mean(list(rare.values()))),
                                mean_request_seconds=validation["mean_seconds"],
                                median_request_seconds=validation["median_seconds"],
                                train_images_per_second=training["images_per_second"],
                                peak_allocated_gib=training["peak_allocated_gib"]))
    write_json(args.output,dict(count=len(names),area_definition="box area < 1024 original visible-image pixels",
                                trials=experiments))


if __name__=="__main__":
    main()
