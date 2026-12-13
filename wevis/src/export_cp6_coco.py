"""Export authoritative CP6 partitions and original (unquantized) YOLO targets."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from PIL import Image

from data import CLASS_NAMES, _read_labels, _index_files
from metrics import _valid_rows

MODES = ("visible", "infrared", "depth")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def triplets(root, expected):
    tables = [_index_files(root / mode, {".png", ".jpg", ".jpeg"}) for mode in MODES]
    keys = set(tables[0])
    if len(keys) != expected or any(set(table) != keys for table in tables):
        raise ValueError(f"Unaligned modality stems under {root}")
    rows = {}
    for k in sorted(keys):
        paths = [table[k] for table in tables]
        sizes = []
        for p in paths:
            with Image.open(p) as image:
                sizes.append(image.size)
        if len(set(sizes)) != 1:
            raise ValueError(f"Unaligned image dimensions: {paths}")
        rows[paths[0].name] = dict(zip(MODES, map(str, paths)), width=sizes[0][0], height=sizes[0][1])
    return rows


def export(args):
    home = args.data.resolve()
    rows = triplets(home / "Train2000", 2000)
    test = triplets(home / "Test1000", 1000)
    source = read(args.folds / "groups.json")
    groups = {r["name"]: r for r in source["images"]}
    names = set(rows)
    if set(groups) != names or list(CLASS_NAMES) != source["class_order"]:
        raise ValueError("CP6 metadata mismatch")
    audit = read(args.audit)["images"]
    if {r["name"] for r in audit} != names:
        raise ValueError("Local scene audit differs from CP6 inventory")
    families = defaultdict(set)
    for row in audit:
        if row["filename_group"]:
            families[row["filename_group"]].add(groups[row["name"]]["fold"])
    if any(len(f) != 1 for f in families.values()):
        raise ValueError("Filename group crosses validation folds")
    labels = _index_files(home / "Train2000" / "labels", {".txt"})
    if set(labels) != {Path(n).stem.casefold() for n in names}:
        raise ValueError("Unexpected Train2000 label inventory")
    categories = [dict(id=i, name=n) for i, n in enumerate(CLASS_NAMES)]
    images, boxes = {}, defaultdict(list)
    nbox = 0
    for idx, (name, row) in enumerate(rows.items(), 1):
        w, h = row["width"], row["height"]
        images[name] = dict(id=idx, file_name=name, width=w, height=h)
        gt = _read_labels(labels[Path(name).stem.casefold()]).numpy()
        if not _valid_rows(gt, 12).all():
            raise ValueError(f"Invalid metric target: {name}")
        for c, x, y, bw, bh in gt.tolist():
            nbox += 1
            bbox = [(x-bw/2)*w, (y-bh/2)*h, bw*w, bh*h]
            boxes[name].append(dict(id=nbox, image_id=idx, category_id=int(c), bbox=bbox,
                                    area=bbox[2]*bbox[3], iscrowd=0))
    emitted, report, seen = {}, [], set()
    for fold in range(5):
        parts = {}
        for split, expected in (("train", 1600), ("val", 400)):
            listing = read(args.folds / f"fold{fold}/{split}.json")
            part = [r["name"] for r in listing]
            if len(part) != expected or len(set(part)) != expected:
                raise ValueError(f"Invalid fold{fold}/{split} count")
            parts[split] = set(part)
            for r in listing:
                paths = [Path(rows[r["name"]][m]).relative_to(home) for m in MODES]
                if [Path(p) for p in r["images"]] != [Path("data") / p for p in paths]:
                    raise ValueError(f"CP6 triplet mismatch: {r['name']}")
                if (groups[r["name"]]["fold"] == fold) != (split == "val"):
                    raise ValueError("CP6 fold assignment mismatch")
            anns = [a for n in part for a in boxes[n]]
            emitted[f"fold{fold}/{split}_coco.json"] = dict(images=[images[n] for n in part],
                annotations=anns, categories=categories, info={}, licenses=[])
        a, b = parts["train"], parts["val"]
        scene = lambda ns: {groups[n]["scene_group"] for n in ns}
        if a & b or a | b != names or scene(a) & scene(b) or b & seen:
            raise ValueError(f"Fold {fold} leakage")
        seen.update(b)
        counts = Counter(box["category_id"] for n in b for box in boxes[n])
        if [counts[i] for i in range(12)] != source["fold_class_box_counts"][fold]:
            raise ValueError("Class counts differ from CP6")
        report.append(dict(fold=fold, train=len(a), val=len(b), val_boxes=sum(counts.values()),
                           train_boxes=nbox-sum(counts.values()), shared_images=0, shared_scene_groups=0))
    if seen != names:
        raise ValueError("Incomplete OOF coverage")
    for filename, obj in emitted.items():
        save(args.output / filename, obj)
    save(args.output / "train_triplets.json", rows)
    save(args.output / "test_inference.json", test)
    summary = dict(train_boxes=nbox, scene_groups=len({g["scene_group"] for g in groups.values()}),
                   test_images=len(test), folds=report)
    save(args.output / "audit.json", summary)
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("../../data"))
    parser.add_argument("--folds", type=Path, default=Path("runs/cp6-folds"))
    parser.add_argument("--audit", type=Path, default=Path("split-groups.json"))
    parser.add_argument("--output", type=Path, default=Path("coco"))
    export(parser.parse_args())
