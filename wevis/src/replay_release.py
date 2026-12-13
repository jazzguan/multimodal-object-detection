"""Rebuild the two released submissions from model outputs, without images or labels."""
import argparse
import gzip
import hashlib
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

from cp20_area_package import payload
from cp20_area_rerank import rerank_area
from cp20_cp18a_3fold import quantize_rows
from cp20_cp21a import Pool
from cp20_cp21a_validate import cross
from cp20_phase45_calibration import xclass_suppress
from cp20_qfreeze import trace
from import_module import read_json, unique_pairs
from run_cp20_cross import aligned

ROOT = Path(__file__).resolve().parents[1]


def python_fuse(data, names, weights, coords, cut, iou, boost, *, return_masks):
    """Use the independent trace implementation for the two frozen WBF stages."""
    if not return_masks or boost != 1 or any(cut) or any(w != 1 for w in coords):
        raise ValueError("Only the released fusion settings are supported")
    rows, ends, masks = [], [0], []
    src, offsets = data
    for j in range(len(names)):
        start = j * len(weights)
        parts = [src[offsets[i]:offsets[i+1]].tolist() for i in range(start, start + len(weights))]
        for box, members in trace(parts, weights, iou):
            rows.append(box)
            masks.append(sum(1 << k for k in members))
        ends.append(len(rows))
    return np.array(rows, dtype=float).reshape(-1, 6), ends, np.array(masks, dtype=np.uint32)


class ReleasePool(Pool):
    def __init__(self, sizes, selected, sources):
        self.sizes = sizes
        self.rows = sources
        self.recipes = {5: (selected["weights"], selected["area"], selected["protect"])}


def load_predictions(folder, hashes, sizes):
    predictions = {}
    for tag, expected in hashes.items():
        if not re.fullmatch(r"[a-z0-9_]+", tag):
            raise ValueError(f"Invalid source name: {tag}")
        buf = (folder / (tag + ".json.gz")).read_bytes()
        if hashlib.sha256(buf).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch: {tag}")
        rows = json.loads(gzip.decompress(buf), object_pairs_hook=unique_pairs)
        if rows.keys() != sizes.keys():
            raise ValueError(f"Incomplete source: {tag}")
        predictions[tag] = rows
    return predictions


def emit(pred, alpha, folder, reference):
    # The original packer wrote/read a six-decimal intermediate before ranking.
    rows = quantize_rows(pred)
    for boxes in rows.values():
        for box in boxes:
            box[5] = float(f"{box[5]:.6f}")
    ranked = rerank_area(rows, alpha)
    folder.mkdir(parents=True, exist_ok=True)
    result = folder / "results.zip"
    with TemporaryDirectory(dir=folder) as temp:
        path = Path(temp) / result.name
        with ZipFile(path, "w") as archive:
            for stem in sorted(ranked):
                archive.writestr(ZipInfo(stem + ".txt"), payload(ranked[stem]),
                                 compress_type=ZIP_DEFLATED, compresslevel=9)
        digest = hashlib.sha256()
        with ZipFile(path) as archive:
            names = sorted(archive.namelist())
            if len(names) != 1000 or len(set(names)) != 1000 or archive.testzip() is not None:
                raise ValueError("Invalid submission archive")
            for name in names:
                digest.update(name.encode() + b"\0" + archive.read(name) + b"\0")
        if digest.hexdigest() != reference["txt_sha256"]:
            raise ValueError(f"Predictions differ from {reference['version']}")
        match = hashlib.sha256(path.read_bytes()).hexdigest() == reference["zip_sha256"]
        path.replace(result)
    status = "identical ZIP" if match else "identical TXT, ZIP container differs"
    print(f"{reference['version']}  {status}  {result}")


def replay(output, *, native=False):
    release = ROOT / "release"
    recipe = read_json(release / "recipe.json")
    sizes = read_json(release / "sizes.json")
    if len(sizes) != 1000 or not all(re.fullmatch(r"[\w-]+", key) for key in sizes):
        raise ValueError("Expected exactly 1000 image IDs")
    names = sorted(sizes)
    sources = load_predictions(release, recipe["sha256"], sizes)
    pool = ReleasePool(sizes, recipe["cp14"], sources)
    fn = None if native else python_fuse
    cp21b, det = recipe["cp21b"], recipe["cp18a"]
    pure, _ = pool.predict(names, 5, (1., 1.), fuse_fn=fn)
    emit(pure, cp21b["vlm_alpha"], output / "44", recipe["outputs"]["44"])
    views = dict.fromkeys(("b_highres", "b_mirror", "b_reverse"), cp21b["point"])
    raw, _ = pool.predict(names, 5, (1., 1.), additions=views, fuse_fn=fn)
    knots = cp21b["calibration"]
    vlm = aligned(raw, names, knots["source"], knots["target"])
    cp18a = xclass_suppress(sources["cp18a"], names)[0]
    settings = (det["power"], det["cut"], det["weight"])
    fused, _ = cross(vlm, sources["teammate"], cp18a, names, settings, fuse_fn=fn)
    emit(fused, cp21b["cross_alpha"], output / "47", recipe["outputs"]["47"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "build")
    parser.add_argument("--native", action="store_true", help="Compile and use the original C++17 backend")
    args = parser.parse_args()
    replay(args.output, native=args.native)
