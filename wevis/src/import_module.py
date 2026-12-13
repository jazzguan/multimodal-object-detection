"""Import and validate immutable CPU prediction caches."""
import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from PIL import Image

QUANTILES = (10, 25, 50, 75, 90, 99)
CHOICES = {
    "paradigm": ("vlm_whole", "vlm_tile", "det_trimodal", "det_rgb_ext"),
    "split_alignment": ("cp6_fold0", "cp6_5fold_oof", "tm_unaligned_29db"),
    "score_type": ("box_presence", "detector_conf", "legacy_presence"),
}


def unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key {key}")
        result[key] = value
    return result


def read_json(path):
    return json.loads(Path(path).read_bytes(), object_pairs_hook=unique_pairs)


def save(path, data):
    path.write_text(json.dumps(data, allow_nan=False, sort_keys=True), encoding="utf-8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_meta(meta):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", meta["module_id"]):
        raise ValueError("invalid module_id")
    for key, options in CHOICES.items():
        if meta[key] not in options:
            raise ValueError(f"invalid {key}")
    if not isinstance(meta["backbone_family"], str) or not meta["backbone_family"].strip():
        raise ValueError("missing backbone_family")
    gate = meta["area_gate_norm"]
    if gate is not None and not (isinstance(gate, list) and len(gate) == 2
                                 and all(type(x) in (int, float) for x in gate)
                                 and 0 <= gate[0] <= gate[1] <= 1):
        raise ValueError("invalid area_gate_norm")
    if type(meta["skip_lowres"]) is not bool:
        raise ValueError("invalid skip_lowres")


def check_rows(rows, name):
    if not isinstance(rows, list):
        raise ValueError(f"{name}: expected list")
    for row in rows:
        if len(row) != 6 or not all(type(x) in (float, int) and math.isfinite(x) for x in row):
            raise ValueError(f"{name}: invalid detection {row}")
        c, x, y, w, h, s = row
        if not (int(c) == c and 0 <= c < 12 and 0 < w <= 1 and 0 < h <= 1
                and 0 <= x <= 1 and 0 <= y <= 1 and 0 <= s <= 1
                and min(x-w/2, y-h/2, 1-x-w/2, 1-y-h/2) >= -1e-8):
            raise ValueError(f"{name}: invalid box {row}")
    return rows


def predictions(path):
    def records():
        if path.is_dir():
            for file in sorted(path.glob("*.json")):
                record = read_json(file)
                if isinstance(record, dict):
                    if record.get("parse_error"):
                        raise ValueError(f"parse error in {file}")
                    yield record.get("name", file.stem), record["predictions"]
                else:
                    yield file.stem, record
        elif path.suffix.lower() == ".zip":
            with ZipFile(path) as archive:
                for entry in archive.infolist():
                    if entry.is_dir():
                        continue
                    if not entry.filename.endswith(".txt"):
                        raise ValueError(f"unexpected ZIP member {entry.filename}")
                    rows = [list(map(float, line.split())) for line in
                            archive.read(entry).decode("utf-8-sig").splitlines() if line.strip()]
                    yield Path(entry.filename).name, rows
        else:
            yield from read_json(path).items()
    return unique_pairs((Path(n).stem, check_rows(rows, n)) for n, rows in records())


def manifests(data, groups, split):
    official = read_json(groups)["images"]
    scenes = unique_pairs((Path(r["name"]).stem, r) for r in official)
    audited = {Path(r["name"]).stem for r in read_json(split)["images"]}
    if set(scenes) != audited or len(scenes) != 2000:
        raise ValueError("CP6 groups and split-groups image manifests disagree")
    partitions = {}
    for r in official:
        if not r["scene_group"] or r["fold"] not in range(5):
            raise ValueError("invalid official fold assignment")
        if partitions.setdefault(r["scene_group"], r["fold"]) != r["fold"]:
            raise ValueError("scene spans CP6 source folds")
    sizes = {}
    for directory, expected in (("Train2000", 2000), ("Test1000", 1000)):
        entries = {}
        for path in (data/directory/"visible").iterdir():
            if path.suffix.lower() in (".jpg", ".jpeg", ".png"):
                if path.stem in entries:
                    raise ValueError(f"duplicate image {path}")
                with Image.open(path) as image:
                    entries[path.stem] = image.size
        if len(entries) != expected:
            raise ValueError(f"incomplete {directory}")
        sizes[directory] = entries
    if set(scenes) != set(sizes["Train2000"]) or set(scenes) & sizes["Test1000"].keys():
        raise ValueError("train/test manifest mismatch")
    return scenes, sizes


def stats(data, sizes):
    scores = [r[5] for rows in data.values() for r in rows]
    counts = [sum(int(r[0]) == c for rows in data.values() for r in rows) for c in range(12)]
    result = dict(mean_boxes=sum(counts)/len(data), per_class=counts)
    for low, label in ((True, "360p"), (False, "1080p")):
        subset = [len(v) for n, v in data.items() if (sizes[n][0] <= 700) == low]
        result["mean_boxes_"+label] = float(np.mean(subset)) if subset else None
    result["test1000_quantiles"] = {f"q{q}": float(np.percentile(scores, q)) if scores else None
                                    for q in QUANTILES}
    return result


def coverage(meta, data, split, scenes, sizes):
    if split == "test1000":
        expected = sizes["Test1000"].keys()
    elif split == "oof_2000":
        expected = scenes.keys()
    elif meta["split_alignment"] == "tm_unaligned_29db":
        if len(data) != 400 or not set(data) <= scenes.keys():
            raise ValueError("unaligned validation must contain 400 training images")
        return
    else:
        expected = {n for n, r in scenes.items() if r["fold"] == 0}
        if len(expected) != 400:
            raise ValueError("invalid CP6 fold0")
    if data.keys() != expected:
        raise ValueError(f"{split}: unexpected/missing stems")


def inputs(cli):
    cli.add_argument("--registry", type=Path, default=Path("module_registry"))
    cli.add_argument("--data", type=Path, default=Path("data"))
    cli.add_argument("--groups", type=Path, default=Path("runs/cp6-folds/groups.json"))
    cli.add_argument("--split", type=Path, default=Path("split-groups.json"))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    inputs(cli)
    for name in ("meta", "fold0", "test"):
        cli.add_argument("--"+name, type=Path, required=True)
    cli.add_argument("--oof", type=Path)
    args = cli.parse_args()
    scenes, sizes = manifests(args.data, args.groups, args.split)
    meta = read_json(args.meta)
    check_meta(meta)
    if bool(args.oof) != (meta["split_alignment"] == "cp6_5fold_oof"):
        cli.error("5-fold alignment requires --oof and vice versa")
    args.registry.mkdir(parents=True, exist_ok=True)
    target = args.registry/meta["module_id"]
    if target.exists():
        raise FileExistsError(target)
    with TemporaryDirectory(dir=args.registry, prefix=".import-") as tmp:
        stage = Path(tmp)/"module"
        stage.mkdir()
        meta["sha256"] = {}
        for key, source in (("fold0_val", args.fold0), ("oof_2000", args.oof), ("test1000", args.test)):
            if source is None:
                continue
            boxes = predictions(source)
            coverage(meta, boxes, key, scenes, sizes)
            if key == "fold0_val":
                fold0 = boxes
            if key == "oof_2000" and any(boxes[n] != rows for n, rows in fold0.items()):
                raise ValueError("OOF and fold0 predictions disagree")
            if key == "test1000":
                meta.update(stats(boxes, sizes["Test1000"]))
            path = stage/(key+".json")
            save(path, boxes)
            meta["sha256"][path.name] = digest(path)
        save(stage/"meta.json", meta)
        stage.rename(target)
    print(target)


if __name__ == "__main__":
    main()
