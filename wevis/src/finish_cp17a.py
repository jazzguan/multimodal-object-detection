"""Select CP17a views on Fold 0 and export the selected detector."""
import hashlib
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from archive_checkpoint import verify_test_zip
from cp17_detector import ROOT, Samples, fuse, image_views, module_meta, predict, read, save, write_cache
from infer_cp17a import load_detector
from phase4_gpu import idle_gpu
from train_cp17a import metrics
from cp2_size_metrics import match_area
from metrics import _average_precision, _rows, evaluate_map

MULTI = [1152, 1280, 1344]
THRESHOLDS = {"ms_flip_wbf65": .65, "ms_flip_wbf70": .70}


def small_ap75(cache, samples):
    counts = np.zeros(12, dtype=int)
    events = [[] for _ in counts]
    for name, paths, labels in samples:
        pred = _rows(cache[Path(name).stem], 6)
        gt = _rows(labels, 5)
        for cls in np.union1d(pred[:, 0], gt[:, 0]).astype(int):
            boxes = pred[pred[:, 0] == cls]
            count, hits, keep = match_area(boxes, gt[gt[:, 0] == cls],
                                          paths["width"] * paths["height"], inclusive=True)
            counts[cls] += count
            events[cls].extend(zip(boxes[keep[:, 5], 5], hits[keep[:, 5], 5]))
    aps = []
    for cls in np.flatnonzero(counts):
        ranked = sorted(events[cls], key=lambda pair: -pair[0])
        hits = np.array([hit for _, hit in ranked], dtype=bool)
        aps.append(_average_precision(np.tile(hits[:, None], (1, 10)), counts[cls])[5]
                   if len(hits) else 0.)
    return float(np.mean(aps)) if aps else None


def summarize(cache, val):
    score = metrics(cache, val)
    common = [row["ap"] for cls, row in score["per_class"].items() if cls not in (1, 7, 11)]
    if len(common) != 9:
        raise ValueError("Unexpected common-class coverage")
    score.update(common9=float(np.mean(common)), small_ap75=small_ap75(cache, val))
    for height in (360, 1080):
        subset = [(cache[Path(n).stem], gt) for n, p, gt in val if p["height"] == height]
        preds, targets = zip(*subset)
        score[f"{height}p"] = dict(count=len(subset), **evaluate_map(preds, targets))
    return score


def rank(trial):
    return tuple(trial[k] for k in ("map50_95", "common9", "map75"))


def main(family="a"):
    train_dir = ROOT / f"runs/cp17{family}-fold0-tri"
    out = ROOT / f"runs/cp17{family}"
    model, state = load_detector(train_dir / "best.pt", family, "cuda")
    epoch = state["epoch"]
    val = Samples("val", 0)
    if family == "a":
        scan = read(out / "epoch-rescore.json")
        if epoch != scan["true_best_epoch"]:
            raise ValueError("Incorrect rescored EMA checkpoint")
        bf16 = scan["bf16"]
        single = read(out / "val-single_1280.json")
    else:
        history = read(train_dir / "history.json")
        if epoch != max(history, key=lambda row: row["map50_95"])["epoch"]:
            raise ValueError("Incorrect best EMA checkpoint")
        bf16 = False
        single = predict(model, val, [1280], False, "cuda", bf16=bf16)
    if state["rgb_only"] or state["fold"] != 0:
        raise ValueError("Incorrect EMA checkpoint")
    caches = {"single_1280": single}
    cached_views = {}
    for idx, (name, paths, _) in enumerate(val, 1):
        views, count = image_views(model, paths, MULTI, True, "cuda", True, bf16)
        cached_views[Path(name).stem] = ([tuple(t.cpu() for t in v) for v in views], count)
        if idx % 50 == 0:
            print(f"Fold 0 views {idx}/{len(val)}", flush=True)
    trials = {"single_1280": summarize(caches["single_1280"], val)}
    for config, iou in THRESHOLDS.items():
        cache = {name: fuse(views[:len(views)-count], iou)
                 for name, (views, count) in cached_views.items()}
        caches[config] = cache
        trials[config] = dict(**summarize(cache, val), iou_thr=iou)
    best_multi = max(THRESHOLDS, key=lambda k: rank(trials[k]))
    iou = THRESHOLDS[best_multi]
    cache = {name: fuse(views, iou, tile_count=count)
             for name, (views, count) in cached_views.items()}
    caches["ms_flip_sahi"] = cache
    trials["ms_flip_sahi"] = dict(**summarize(cache, val), iou_thr=iou, tile_weight=.5)
    best = max(trials, key=lambda k: rank(trials[k]))
    save(out / "tta-ablation.json", dict(selected=best, best_epoch=epoch, trials=trials))
    save(out / "val-400.json", dict(count=len(val), metrics=trials[best], tta=best, best_epoch=epoch))
    module = out / "module_export"
    write_cache(module / "fold0_val.json", caches[best], val)
    sahi = best == "ms_flip_sahi"
    multi = best != "single_1280"
    print(f"Selected {best} for Test1000", flush=True)
    test = Samples("test", 0)
    predictions = predict(model, test, MULTI if multi else [1280], multi, "cuda",
                          sahi=sahi, iou_thr=trials[best].get("iou_thr", .65), bf16=bf16)
    write_cache(module / "test1000.json", predictions, test)
    visible = Path(test[0][1]["visible"]).parent
    tmp = out / "results.tmp"
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as z:
        for name, rows in predictions.items():
            z.writestr(name + ".txt", "".join(" ".join(map(str, row)) + "\n" for row in rows))
    verify_test_zip(tmp, visible)
    tmp.replace(out / "results.zip")
    save(module / "meta.json", module_meta(family, False, sahi))
    save(out / "module-sha256.json", {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                     for p in sorted(module.glob("*.json"))})


if __name__ == "__main__":
    with idle_gpu():
        main()
