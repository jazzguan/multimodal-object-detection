"""Run the Fold 0 CP15a/b gates before fitting any Test1000 inference weights."""
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

from PIL import Image

from archive_checkpoint import verify_test_zip
from compare_vlm import get_prediction, heldout, write_json
from data import CLASS_NAMES, _read_labels
from ensemble_wevis import fuse
from main import open_dataset
from metrics import evaluate_map
from run_cp2 import serving
from run_cp7a import cached, load, rows
from run_cp8a import BASE, FOLD, train
from run_cp11a import save_records
from run_cp11b import small_metrics
from tile_geometry import crop_grid, project_small

A = Path("runs/cp15a")
B = Path("runs/cp15b")
ANCHOR = Path("runs/cp11b/fused")
WHOLE = ["normal", "mirror", "1080"]
MODES = {"corners25": (0.25, 4), "corners10": (0.10, 4), "five25": (0.25, 5)}


def merge(sources, weights, iou, rule="all"):
    return fuse(sources, [[w]*12 for w in weights], iou, rule)


def collect(model, split, mode, names, data):
    full = split == "test"
    train_data = FOLD
    extra = ["--tile-prob", "0.5", "--tile-overlap", "0.25", "--tile-min-vis", "0.60"]
    if full:
        train_data = A/"full-data"
        write_json(train_data/"train.json", load(FOLD/"train.json") + load(FOLD/"val.json"))
        write_json(train_data/"val.json", [])
        extra.append("--all-train")
    weights = train(A/model/("full" if full else "fold0"), train_data, BASE.parent/model,
                    epochs=6, cosine=True, flip=True, extra=extra)
    root = A/model/split
    overlap, count = MODES[mode]
    tiles = [f"tile{round(overlap*100)}-{i}" for i in range(count)]
    alias = f"cp15-{model}-{split}"
    def path(view, name):
        return root/view/"samples"/(name+".json")
    def request(job):
        view, name = job
        region = None
        if view in tiles:
            with Image.open(data[name][0]) as rgb:
                size = rgb.size
            region = crop_grid(size, overlap)[tiles.index(view)]
        retries = []
        for penalty in (1.08, 1.18):
            rec = get_prediction(alias, name, data[name], 18571, 1280, penalty,
                                 ["<|im_end|>", "<|endoftext|>"], 1080 if view=="1080" else 1280,
                                 False, view=="mirror", False, 20, crop=region, upscale_crop=True)
            if not rec["parse_error"] and rec["finish_reason"] == "stop":
                break
            retries.append(dict(parse_error=rec["parse_error"], finish_reason=rec["finish_reason"],
                                seconds=rec["seconds"]))
            write_json(root/"failed"/view/(name+".json"), rec)
        else:
            raise ValueError(f"Invalid generation: {view}/{name}")
        boxes = rows(rec, False, True)
        if region:
            boxes = project_small(boxes, size, region)
        write_json(path(view, name), dict(name=name, crop=region, predictions=boxes,
                   ranking_scores=[b[5] for b in boxes], parse_error=None,
                   seconds=rec["seconds"]+sum(r["seconds"] for r in retries), retries=retries,
                   rejected_rows=rec["rejected_rows"]))
    jobs = [(v,n) for v in WHOLE+tiles for n in names if not path(v,n).is_file()]
    if jobs:
        root.mkdir(parents=True, exist_ok=True)
        with serving(weights, alias, root/"server.log"), ThreadPoolExecutor(8) as pool:
            list(pool.map(request, jobs))
    output = dict(whole=[], tiles=[], candidate=[], seconds=[], rejected=0, retry_parse_errors=0, retry_truncations=0)
    for n in names:
        records = [load(path(v,n)) for v in WHOLE+tiles]
        retries = [attempt for r in records for attempt in r.get("retries", [])]
        output["retry_parse_errors"] += sum(bool(r["parse_error"]) for r in retries)
        output["retry_truncations"] += sum(r["finish_reason"] == "length" for r in retries)
        boxes = [r["predictions"] for r in records]
        whole = merge(boxes[:3], [1]*3, .55)
        local = merge(boxes[3:], [1]*count, .55, "present")
        output["whole"].append(whole)
        output["tiles"].append(local)
        output["candidate"].append(merge([whole, local], [3,1], .65))
        output["seconds"].append(sum(r["seconds"] for r in records))
        output["rejected"] += sum(r["rejected_rows"] for r in records)
    return output


def trial(models, split, mode, names, data, targets=None):
    anchor = [r["predictions"] for r in cached(ANCHOR, split, names)]
    outputs = [collect(model, split, mode, names, data) for model in models]
    fused = [merge(list(sources), [3]+[1]*len(models), .65)
             for sources in zip(anchor, *(o["candidate"] for o in outputs), strict=True)]
    seconds = [sum(times) for times in zip(*(o["seconds"] for o in outputs), strict=True)]
    report = dict(count=len(names), models=models, mode=mode, parse_errors=0, token_limit_replies=0,
                  rejected_rows=sum(o["rejected"] for o in outputs), mean_candidate_seconds=mean(seconds),
                  retry_parse_errors=sum(o["retry_parse_errors"] for o in outputs),
                  retry_truncations=sum(o["retry_truncations"] for o in outputs))
    if targets is not None:
        pixels = []
        for n in names:
            with Image.open(data[n][0]) as im:
                pixels.append(im.width*im.height)
        report["members"] = {}
        for model, out in zip(models, outputs, strict=True):
            whole = evaluate_map(out["whole"], targets)
            report["members"][model] = dict(whole=whole, whole_vs_cp13a=whole["map50_95"]-.4357008848932316,
                tiles=evaluate_map(out["tiles"], targets), small_tiles=small_metrics(out["tiles"], targets, pixels))
        report["anchor"] = evaluate_map(anchor, targets)
        report["metrics"] = evaluate_map(fused, targets)
        report["gain"] = report["metrics"]["map50_95"]-report["anchor"]["map50_95"]
        report["light_gain"] = class_ap(report, "light")-report["anchor"]["per_class"][CLASS_NAMES.index("light")]["ap"]
    return fused, report


def class_ap(report, name):
    return report["metrics"]["per_class"][CLASS_NAMES.index(name)]["ap"]


def main():
    os.environ.update(WEVIS_PHASE4="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      OMP_NUM_THREADS="4", WEVIS_FOLD_DATA=str(FOLD))
    names, data = heldout()
    targets = [_read_labels(data[n][3]) for n in names]
    def validate(models, mode):
        return trial(models, "val", mode, names, data, targets)
    models = ["wevis4"]
    boxes, first = validate(models, "corners25")
    passed = first["gain"] >= .0035 and first["light_gain"] >= 0
    reports = [first]
    best = first
    if passed:
        both = models + ["wevis2"]
        alt_boxes, alt = validate(both, "corners25")
        reports.append(alt)
        if alt["gain"] > first["gain"] and alt["light_gain"] >= 0:
            models, boxes, best = both, alt_boxes, alt
    write_json(A/"ablation.json", reports)
    write_json(A/"val-400.json", best)
    write_json(A/"selected.json", dict(passed=passed, models=models, mode="corners25"))
    save_records(A, names, boxes, "val")
    if not passed:
        return
    test = open_dataset(Path("data/Test1000"), 640, labeled=False)
    test_data = dict(zip(test.names, test.samples, strict=True))
    def package(root, mode):
        preds, summary = trial(models, "test", mode, test.names, test_data)
        save_records(root, test.names, preds, "test")
        verify_test_zip(root/"results.zip", Path("data/Test1000/visible"))
        write_json(root/"results-summary.json", summary)
    package(A, "corners25")

    trials = {"corners25": (boxes, best)}
    for mode in ("corners10", "five25"):
        trials[mode] = validate(models, mode)
    for _, report in trials.values():
        report["gain_vs_cp15a"] = report["gain"] - best["gain"]
        report["time_ratio_vs_cp15a"] = report["mean_candidate_seconds"]/best["mean_candidate_seconds"]
        report["class_gain_vs_cp15a"] = {k: class_ap(report,k)-class_ap(best,k) for k in ("sign","person","light")}
    mode = max(trials, key=lambda m: trials[m][1]["gain"])
    boxes, report = trials[mode]
    passed = report["gain_vs_cp15a"] >= .002
    write_json(B/"ablation.json", {m:r for m, (_,r) in trials.items()})
    write_json(B/"selected.json", dict(passed=passed, models=models, mode=mode))
    write_json(B/"val-400.json", report)
    save_records(B, names, boxes, "val")
    if passed:
        package(B, mode)


if __name__ == "__main__":
    main()
