"""Train and evaluate the offline CP21a two-view recipe on one locked GPU."""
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
from run_cp16a import infer, read, validate
from run_cp8a import BASE, FOLD, TRAIN
from vision_pilot import load_views

ROOT = Path("runs/cp21a")
VIEWS = (("highres", 1920, 896), ("mirror", 1920, 896))


def train(stage, data, flags):
    out = ROOT / stage / "training"
    done = out / "finished.json"
    if not done.exists():
        subprocess.run([TRAIN, "train_wevis.py", "--resume-epochs", "--base", BASE, "--data", data,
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
    for n in sample:
        sizes = [im.size for im in load_views(data[n][:3], 1920, 896)]
        assert sizes == ([(640, 360)] * 3 if n in groups[640] else [(1920, 1080), (896, 504), (896, 504)])
    out = train("smoke", FOLD, ["--epochs", "3", "--smoke"])
    logs = read(out / "training.json")
    assert len(logs) == 3 and all(math.isfinite(r["train_loss"]) for r in logs)
    root = out.parent
    infer(BASE, "cp21a-smoke", root, sample, data, VIEWS[:1], 1)
    records = [read(root / "highres/samples" / (n + ".json")) for n in sample]
    report = dict(count=len(records), images=sample, optimizer_steps=len(logs), rgb=1920, sensor=896,
                  peak_allocated_gib=max(r["peak_allocated_gib"] for r in logs),
                  step_seconds=mean(r["step_seconds"] for r in logs),
                  seconds_per_image=mean(r["seconds"] for r in records),
                  retries=len(list((root / "retries").glob("*/*.json"))), oom=0,
                  truncations=sum(r["finish_reason"] == "length" for r in records),
                  parse_errors=sum(bool(r["parse_error"]) for r in records))
    write_json(ROOT / "smoke.json", report)
    if any(report[k] for k in ("retries", "truncations", "parse_errors")):
        raise RuntimeError(report)


def predict(stage, weights, names, data):
    folder = ROOT / stage
    expected = 400 if stage == "val400" else 1000
    keys = [Path(n).stem for n in names]
    assert len(keys) == len(set(keys)) == expected
    infer(weights, "cp21a-" + stage, folder, names, data, VIEWS, 8)
    results = {}
    for view, _, _ in VIEWS:
        samples = folder / view / "samples"
        assert {p.name for p in samples.glob("*.json")} == {n + ".json" for n in names}
        boxes = []
        for n in names:
            rec = read(samples / (n + ".json"))
            assert rec["name"] == n
            validate(rec)
            boxes.append(scores(rec))
        results[view] = boxes
    results["merged"] = [combine(pair, [1., 1.], .55) for pair in zip(*results.values(), strict=True)]
    for view, rows in results.items():
        for boxes in rows:
            for cls, x, y, w, h, score in boxes:
                assert int(cls) == cls and 0 <= cls < 12 and w > 0 and h > 0
                assert all(0 <= v <= 1 for v in (x, y, w, h, score))
        path = folder / (view + ".json")
        write_json(path, dict(zip(keys, rows, strict=True)))
        assert set(read(path)) == set(keys)
    return results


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
    predictions = predict("val400", weights, names, data)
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
    retries = [read(p) for p in (ROOT / "val400/retries").glob("*/*.json")]
    errors = sum(bool(r["parse_error"]) for r in retries)
    truncated = sum(r["finish_reason"] == "length" for r in retries)
    gate = metrics["merged"]["map50_95"] >= .435 and errors == truncated == 0
    write_json(ROOT / "val-400.json", dict(count=400, views=metrics, promoted=gate, threshold=.435,
                                            parse_errors=errors, truncations=truncated, retries=len(retries)))
    if gate:
        full = ROOT / "full-data"
        write_json(full / "train.json", parts)
        write_json(full / "val.json", [])
        weights = train("full", full, ["--epochs", "6", "--all-train"]) / "merged"
        test = open_dataset(Path("data/Test1000"), 640, labeled=False)
        predict("test1000", weights, test.names, dict(zip(test.names, test.samples, strict=True)))
    write_json(ROOT / "completed.json", dict(promoted=gate, validated_views=800, test_views=2000 if gate else 0))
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
