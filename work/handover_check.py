"""Handover health check: static integrity of data, splits, weights, caches, and the best submission.

Run: D:\\NN\\.venv\\Scripts\\python.exe work/handover_check.py
Read-only: does not write into data/runs; only prints a report.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "baseline"))
os.environ["MMD_LABEL_DIR"] = "labels_clean"
os.environ["YOLO_AUTOINSTALL"] = "False"

from competition import NAMES, TEST_ROOT, TRAIN_ROOT, WORK, checked_pairs, verify_archive  # noqa: E402

RUNS = {
    "yolo11s": WORK / "runs" / "rgbdt-s-960-v1" / "weights" / "best.pt",
    "yolo26s": WORK / "runs" / "rgbdt-yolo26s-960-v1" / "weights" / "best.pt",
    "faster_rcnn": WORK / "runs" / "rgbdt-faster-rcnn-768-pilot" / "weights" / "best.pt",
    "yolo12s": WORK / "runs" / "rgbdt-yolo12s-768-pilot" / "weights" / "best.pt",
    "yolov8s_p2": WORK / "runs" / "rgbdt-yolov8s-p2-768-pilot" / "weights" / "best.pt",
}
EXPECTED_VAL_HASH = "31d4852de4a19bc010f443cef1670e287bdafdff6cb2ed8bb4ddcea008d893b1"
BEST_ZIP = WORK / "results-submitted-0521.zip"
EXPECTED_BEST_SHA = "E7E98EB5330C7ADF440E4617A68C473BBB9B8DA7A03A43C88925106B11BA920B"


def cache_key(weights: Path, split: str, imgsz: int, faster_rcnn: bool = False) -> str:
    identity = f"{weights.resolve()}:{weights.stat().st_size}:{weights.stat().st_mtime_ns}:{split}:{imgsz}"
    if faster_rcnn:
        identity += ":faster_rcnn"
    return hashlib.sha256(identity.encode()).hexdigest()[:16]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


report: dict = {"ok": True, "errors": [], "warnings": []}


def fail(msg: str) -> None:
    report["ok"] = False
    report["errors"].append(msg)


# 1. data pairing and counts
train_paths = checked_pairs(TRAIN_ROOT)
test_paths = checked_pairs(TEST_ROOT)
report["train_images"] = len(train_paths)
report["test_images"] = len(test_paths)
if len(train_paths) != 2000:
    fail(f"Train2000 expected 2000 pairs, got {len(train_paths)}")
if len(test_paths) != 1000:
    fail(f"Test1000 expected 1000 pairs, got {len(test_paths)}")

# 2. cleaned labels
label_files = list((TRAIN_ROOT / "labels_clean").glob("*.txt"))
box_total = 0
for f in label_files:
    box_total += sum(1 for line in f.read_text(encoding="utf-8").splitlines() if line.strip())
report["labels_clean_files"] = len(label_files)
report["labels_clean_boxes"] = box_total
if len(label_files) != len(train_paths):
    fail(f"labels_clean has {len(label_files)} files for {len(train_paths)} images")
if box_total != 14415:
    report["warnings"].append(f"cleaned box count {box_total} != documented 14415")

# 3. split hash and size
val_lines = [x for x in (WORK / "splits" / "val.txt").read_text(encoding="utf-8").splitlines() if x]
val_names = [Path(x).name for x in val_lines]
val_hash = hashlib.sha256("\n".join(val_names).encode()).hexdigest()
report["val_entries"] = len(val_lines)
report["val_hash"] = val_hash
report["val_hash_expected"] = EXPECTED_VAL_HASH
if val_hash != EXPECTED_VAL_HASH:
    fail(f"val.txt hash mismatch: {val_hash}")
if len(val_lines) != 400:
    fail(f"val.txt expected 400 entries, got {len(val_lines)}")
train_entries = len([x for x in (WORK / "splits" / "train.txt").read_text(encoding="utf-8").splitlines() if x])
report["train_entries"] = train_entries
if train_entries != 1757:
    report["warnings"].append(f"train entries {train_entries} != documented 1757")

# 4. checkpoints
report["checkpoints"] = {}
for name, path in RUNS.items():
    if not path.is_file():
        fail(f"missing checkpoint {name}: {path}")
        continue
    report["checkpoints"][name] = {
        "size_mb": round(path.stat().st_size / 1e6, 1),
        "mtime": path.stat().st_mtime_ns,
    }

# 5. prediction caches for the winning configuration
report["cache"] = {}
for name in ("yolo11s", "yolo26s", "faster_rcnn"):
    for split in ("val", "test"):
        w = RUNS[name]
        key = cache_key(w, split, 960, faster_rcnn=(name == "faster_rcnn"))
        exists = (WORK / "ensemble_cache" / f"{key}.json").is_file()
        report["cache"][f"{name}_{split}_960"] = {"key": key, "exists": exists}
        if not exists:
            report["warnings"].append(f"no cached predictions for {name} {split} 960 (key {key})")

# 6. best submission archive
if BEST_ZIP.is_file():
    report["best_zip"] = {"size": BEST_ZIP.stat().st_size, "sha256": sha256_file(BEST_ZIP)}
    if report["best_zip"]["sha256"] != EXPECTED_BEST_SHA:
        fail(f"best zip sha256 mismatch: {report['best_zip']['sha256']}")
    try:
        verify_archive(BEST_ZIP)
    except Exception as exc:  # noqa: BLE001
        fail(f"verify_archive failed: {exc}")
    with zipfile.ZipFile(BEST_ZIP) as z:
        report["best_zip"]["members"] = len(z.namelist())
else:
    fail(f"missing best zip: {BEST_ZIP}")

print(json.dumps(report, indent=2, ensure_ascii=False))
