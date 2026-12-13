"""Archive an evaluated checkpoint from the current feature branch and record its prediction."""
import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path


def checkpoint_name(value: str) -> str:
    if not re.fullmatch(r"cp\d+[a-z]?", value):
        raise argparse.ArgumentTypeError(f"Expected checkpoint like cp14a, got {value!r}")
    return value


def verify_test_zip(zip_path: Path, test_visible: Path) -> None:
    expected = {p.stem + ".txt" for p in test_visible.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")}
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        if len(expected) != 1000 or len(names) != 1000 or expected != set(names) or z.testzip():
            raise ValueError("Unexpected Test1000 zip contents")
        for name in names:
            raw = z.read(name).decode("utf8")
            lines = [line.strip() for line in raw.splitlines() if line.strip()]
            if len(lines) > 100:
                raise ValueError(f"{name} has {len(lines)} boxes (> 100)")
            for line in lines:
                parts = line.split()
                if len(parts) != 6:
                    raise ValueError(f"Invalid row in {name}: {line!r}")
                cls = int(parts[0])
                cx, cy, w, h, conf = map(float, parts[1:])
                if not (0 <= cls < 12 and 0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0 and 0.0 <= conf <= 1.0):
                    raise ValueError(f"Out-of-range values in {name}: {line!r}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkpoint", type=checkpoint_name)
    cli.add_argument("commit")
    cli.add_argument("artifacts", type=Path, help="Contains validation report and results.zip")
    cli.add_argument("--test-visible", type=Path, required=True)
    cli.add_argument("--archive-root", type=Path, help="Archive and ledger directory")
    cli.add_argument("--full-train", action="store_true", help="Archive the CP6 Train2000 run without a validation estimate")
    cli.add_argument("--oof-2000", action="store_true", help="Archive a full 5-fold 2000-image OOF checkpoint (expects oof-2000.json)")
    cli.add_argument("--cross-paradigm", action="store_true", help="Archive a cross-paradigm fusion checkpoint (expects results-summary.json)")
    cli.add_argument("--label", default=None, help="Optional version name in score-pred-real.txt (defaults to wevis2-<cp>)")
    args = cli.parse_args()
    if sum(bool(x) for x in (args.full_train, args.oof_2000, args.cross_paradigm)) > 1:
        raise ValueError("Specify at most one of --full-train, --oof-2000, --cross-paradigm")
    root = Path(__file__).resolve().parent
    commit = subprocess.check_output(["git", "rev-parse", "--short", args.commit + "^{commit}"], cwd=root, text=True).strip()
    branch = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=root, text=True).strip()
    branch_slug = re.sub(r"[^A-Za-z0-9._-]+", "-", branch).strip("-") or "detached"
    archive = args.archive_root.resolve() if args.archive_root else root.parent / "resultszip"
    relative = Path(f"{branch_slug}-{commit}") / args.checkpoint
    destination = archive / relative

    if args.full_train:
        report_name = "results-summary.json"
    elif args.oof_2000:
        report_name = "oof-2000.json"
    elif args.cross_paradigm:
        report_name = "results-summary.json"
    else:
        report_name = "val-400.json"

    val = json.loads((args.artifacts / report_name).read_text(encoding="utf8"))
    if args.full_train:
        if (args.checkpoint != "cp6" or val["training_images"] != 2000 or val["validation_images"] != 0
                or val["test_images"] != 1000 or val["final_step"]["images"] != 2000 or val["parse_errors"]):
            raise ValueError("Invalid CP6 full-data result")
        pred = ""
        val_images = "0"
    elif args.oof_2000:
        if val["count"] != 2000:
            raise ValueError(f"Expected 2000 OOF images, got {val.get('count')}")
        pred = f"{val['metrics']['map50_95']:.4f}"
        val_images = "2000"
    elif args.cross_paradigm:
        if "metrics" in val and "count" in val:
            pred = f"{val['metrics']['map50_95']:.4f}"
            val_images = str(val["count"])
        elif "double_blind_val" in val and "unleaked_double_blind" in val["double_blind_val"]:
            db = val["double_blind_val"]["unleaked_double_blind"]
            score = db["fused_map"]
            pred = f"{(score / 100.0 if score > 1.0 else score):.4f}"
            val_images = str(db["images"])
        else:
            raise ValueError("Cross-paradigm results-summary.json missing metrics or double_blind_val")
    else:
        if val["count"] != 400 or ("seconds_by_image" in val and len(val["seconds_by_image"]) != 400):
            raise ValueError("Expected all 400 validation images")
        pred = f"{val['metrics']['map50_95']:.4f}"
        val_images = "400"

    verify_test_zip(args.artifacts / "results.zip", args.test_visible)

    files = [report_name, "results.zip"]
    if args.checkpoint not in {f"cp{i}" for i in range(7)}:
        for name in ("val-400.json", "oof-2000.json", "results-summary.json", "ablations.json", "ablation.json", "selected.json", "training.json", "reward-curves.json"):
            if name not in files and (args.artifacts / name).is_file():
                files.append(name)

    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        for name in files:
            if (args.artifacts / name).read_bytes() != (destination / name).read_bytes():
                raise FileExistsError(destination / name)
    else:
        with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
            staged = Path(tmp) / args.checkpoint
            staged.mkdir()
            for name in files:
                shutil.copyfile(args.artifacts / name, staged / name)
            staged.rename(destination)

    ledger = archive / "score-pred-real.txt"
    rows = (list(csv.reader(ledger.read_text(encoding="utf8").splitlines(), delimiter="\t"))
            if ledger.exists() else [["version", "submission", "pred", "validation_images", "real", "package", "validation_report"]])
    path = (relative / "results.zip").as_posix()
    if not any(len(row) > 5 and row[5] == path for row in rows):
        report = (relative / report_name).as_posix()
        version = args.label or f"wevis2-{args.checkpoint}"
        rows.append([version, "未提交", pred, val_images, "", path, report])
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf8", newline="", dir=archive, delete=False) as f:
            csv.writer(f, delimiter="\t", lineterminator="\n").writerows(rows)
        os.replace(f.name, ledger)
    print(destination)


if __name__ == "__main__":
    main()
