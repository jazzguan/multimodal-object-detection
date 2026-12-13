"""Train and evaluate the offline CP21b three-view recipe on one locked GPU."""
import hashlib
import math
import os
import subprocess
from pathlib import Path
from statistics import mean

from PIL import Image
from compare_vlm import heldout, write_json
from data import _read_labels, CLASS_NAMES
from evaluate_cp16a import combine, scores, summary
from main import open_dataset
from phase4_gpu import idle_gpu
from run_cp11b import small_metrics
from run_cp16a import MODEL, infer, read, validate
from run_cp8a import FOLD, TRAIN
from collections import Counter
from transformers import AutoProcessor
from augment_wevis import pseudocolor
from cp21b import PROMPT, REVERSE, promote, token_weights
from vision_pilot import load_views

ROOT = Path("runs/cp21b")
VIEWS = (("highres", 1920, 896), ("mirror", 1920, 896), ("reverse", 1920, 896))
PROMPTS = dict(highres=PROMPT, mirror=PROMPT, reverse=REVERSE)


def train(stage, data, flags):
    out = ROOT / stage / "training"
    done = out / "finished.json"
    if not done.exists():
        subprocess.run([TRAIN, Path(__file__).with_name("train_wevis.py"), "--bidirectional-order",
                        "--coord-loss-weight", "--pseudocolor", "--lr", "1e-4", "--accumulate", "4", "--rank", "16", "--resume-epochs", "--base", MODEL, "--data", data,
                        "--output", out, "--edge", "1920", "--sensor-edge", "896",
                        "--augment", "flip", "--cosine", *flags], check=True)
        write_json(done, {"complete": True})
    return out


def smoke(names, data):
    groups = {640: [], 1920: []}
    for name in names:
        with Image.open(data[name][0]) as im:
            groups[im.width].append(name)
    sample = groups[640][:2] + groups[1920][:8]
    assert len(sample) == 10
    processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    answers = {r["name"]: r["answer"] for r in read(FOLD/"val.json")}
    grids, counts = {}, Counter()
    for n in sample:
        views = pseudocolor(load_views(data[n][:3], 1920, 896))
        grid = processor.image_processor(images=views, return_tensors="pt")["image_grid_thw"].tolist()
        print("image_grid_thw", n, grid)
        expected = [[1, 22, 40]]*3 if n in groups[640] else [[1, 68, 120], [1, 32, 56], [1, 32, 56]]
        if grid != expected:
            raise ValueError((n, grid))
        grids[n] = grid
        text = answers[n] + "<|im_end|>"
        enc = processor.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        counts.update(token_weights(text, enc.offset_mapping))
    print("weight_counts", counts)
    assert set(counts) == {.5, 1., 1.5, 2.}
    out = train("smoke", FOLD, ["--epochs", "3", "--smoke"])
    logs = read(out / "training.json")
    if len(logs) != 3 or not all(math.isfinite(r[k]) for r in logs for k in ("train_loss", "val_loss")):
        raise ValueError(logs)
    root = out.parent
    infer(MODEL, "cp21b-smoke", root, sample, data, VIEWS, 4, color=True, prompts=PROMPTS)
    records = [read(root / view / "samples" / (n + ".json")) for view in PROMPTS for n in sample]
    report = dict(weight_counts=counts, depth_audit=read(ROOT/"depth.json"), views=list(PROMPTS),
                  image_grid_thw=grids, steps=logs, model=str(MODEL),
                  depth_source={"360p": "decoded 8-bit JPEG", "1080p": "16-bit PNG"},
                  requests=[dict(name=r["name"], prompt_tokens=r["prompt_tokens"], seconds=r["seconds"],
                                 coordinate_std_count=len(r["posterior"]["coordinate_std"])) for r in records],
                  count=len(sample), records=len(records), images=sample, optimizer_steps=len(logs), rgb=1920, sensor=896,
                  peak_allocated_gib=max(r["peak_allocated_gib"] for r in logs),
                  step_seconds=mean(r["step_seconds"] for r in logs),
                  seconds_per_image=mean(r["seconds"] for r in records),
                  retries=sum(r["http_retries"] for r in records) + len(list((root / "retries").glob("*/*.json"))), oom=0,
                  truncations=sum(r["finish_reason"] == "length" for r in records),
                  parse_errors=sum(bool(r["parse_error"] or r["rejected_rows"]) for r in records))
    print(report, flush=True)
    write_json(ROOT / "smoke.json", report)
    if any(report[k] for k in ("retries", "truncations", "parse_errors")):
        raise RuntimeError(report)


def predict(stage, weights, names, data):
    folder = ROOT / stage
    expected = 400 if stage == "val400" else 1000
    keys = [Path(n).stem for n in names]
    assert len(keys) == len(set(keys)) == expected
    infer(weights, "cp21b-" + stage, folder, names, data, VIEWS, 8, color=True, prompts=PROMPTS)
    failures = [read(p) for p in (folder/"retries").glob("*/*.json")]
    audit = dict(records=0, retries=len(failures), parse_errors=0, truncations=0)
    results = {}
    for view, _, _ in VIEWS:
        samples = folder / view / "samples"
        assert {p.name for p in samples.glob("*.json")} == {n + ".json" for n in names}
        boxes = []
        for n in names:
            rec = read(samples / (n + ".json"))
            assert rec["name"] == n
            validate(rec)
            audit["records"] += 1
            audit["retries"] += rec["http_retries"]
            audit["parse_errors"] += bool(rec["rejected_rows"] or rec["parse_error"])
            audit["truncations"] += rec["finish_reason"] == "length"
            boxes.append(scores(rec))
        results[view] = boxes
    results["merged"] = [combine(pair, [1.] * len(VIEWS), .55) for pair in zip(*results.values(), strict=True)]
    for view, rows in results.items():
        for boxes in rows:
            for cls, x, y, w, h, score in boxes:
                assert int(cls) == cls and 0 <= cls < 12 and w > 0 and h > 0
                assert all(0 <= v <= 1 for v in (x, y, w, h, score))
        path = folder / (view + ".json")
        write_json(path, dict(zip(keys, rows, strict=True)))
        assert set(read(path)) == set(keys)
    for r in failures:
        audit["truncations"] += r["finish_reason"] == "length"
        audit["parse_errors"] += bool(r["parse_error"] or r["rejected_rows"])
        audit["retries"] += r["http_retries"]
    write_json(folder/"audit.json", audit)
    if stage == "test1000" and audit != dict(records=3000, retries=0, parse_errors=0, truncations=0):
        raise RuntimeError(audit)
    return results, audit


def main():
    names, data = heldout()
    parts = []
    for part, count in (("train", 1600), ("val", 400)):
        rows = read(FOLD / (part + ".json"))
        assert len(rows) == count
        for row in rows:
            for p, channel in zip(row["images"], ("visible", "infrared", "depth"), strict=True):
                assert Path(p).resolve() == (Path("data/Train2000") / channel / row["name"]).resolve()
        parts.extend(rows)
    smoke(names, data)
    weights = train("fold0", FOLD, ["--epochs", "6"]) / "merged"
    predictions, audit = predict("val400", weights, names, data)
    targets = [_read_labels(data[n][3]) for n in names]
    pixels = []
    for n in names:
        with Image.open(data[n][0]) as im:
            pixels.append(im.width * im.height)
    metrics = {}
    for view, boxes in predictions.items():
        m = summary(boxes, targets)
        for cls in ("sign", "person"):
            m[cls] = m["per_class"][CLASS_NAMES.index(cls)]["ap"]
        m["small"] = small_metrics(boxes, targets, pixels)
        metrics[view] = m
    gate = promote(metrics["merged"], audit)
    write_json(ROOT / "val-400.json", dict(count=400, views=metrics, promoted=gate, threshold=.455,
                                            light_threshold=.43, **audit))
    if gate:
        full = ROOT / "full-data"
        write_json(full / "train.json", parts)
        write_json(full / "val.json", [])
        weights = train("full", full, ["--epochs", "6", "--all-train"]) / "merged"
        test = open_dataset(Path("data/Test1000"), 640, labeled=False)
        predict("test1000", weights, test.names, dict(zip(test.names, test.samples, strict=True)))
    write_json(ROOT / "completed.json", dict(promoted=gate, validated_views=1200, test_views=3000 if gate else 0))
    exports = [ROOT / p for p in ("smoke.json", "completed.json", "val-400.json")]
    for stage in (["val400", "test1000"] if gate else ["val400"]):
        exports.extend((ROOT / stage).glob("*.json"))
    lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(ROOT)}" for p in sorted(exports)]
    (ROOT / "sha256.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    # run_cp16a sets the per-operation lock flag on import. Hold one lock across all stages.
    with idle_gpu():
        os.environ.pop("WEVIS_PHASE4", None)
        os.environ.pop("WEVIS_PHASE3", None)
        main()
