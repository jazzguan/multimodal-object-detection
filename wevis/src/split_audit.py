"""Audit filename-based sequence evidence without changing the historical split."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from compare_vlm import heldout, write_json


def audit(output):
    val, samples = heldout()
    val = set(val)
    if len(samples) != 2000 or not val <= samples.keys():
        raise ValueError("Unexpected Train2000 split")
    groups = defaultdict(list)
    rows = []
    for name in sorted(samples):
        stem = Path(name).stem
        prefix, sep, frame = stem.rpartition("_")
        known = bool(sep and frame.isdecimal())
        row = dict(name=name, split="val" if name in val else "train",
                   filename_group=prefix.removesuffix("_suppl") if known else None,
                   frame=int(frame) if known else None)
        if known:
            groups[row["filename_group"]].append(row)
        rows.append(row)
    mixed, neighbors = [], []
    for group, items in groups.items():
        if len({r["split"] for r in items}) == 2:
            mixed.append(group)
            for a in items:
                for b in items:
                    if a["split"] == "val" and b["split"] == "train" and abs(a["frame"]-b["frame"]) <= 1:
                        neighbors.append([a["name"], b["name"]])
    # Bare numeric IDs do not encode a clip, but consecutive IDs with nearly
    # identical thumbnails can still expose cross-split temporal redundancy.
    bare = {r["name"]: r for r in rows if r["filename_group"] is None}
    numeric_neighbors = []
    for name, row in bare.items():
        path = Path(name)
        if not path.stem.isdecimal():
            continue
        after = f"{int(path.stem)+1:0{len(path.stem)}d}{path.suffix}"
        if after not in bare or bare[after]["split"] == row["split"]:
            continue
        thumbs = []
        for n in (name, after):
            with Image.open(samples[n][0]) as im:
                thumbs.append(np.asarray(im.convert("L").resize((32, 18)), dtype=np.float32))
        numeric_neighbors.append(dict(pair=[name, after], luma_mae=float(abs(thumbs[0]-thumbs[1]).mean())))
    write_json(output, dict(images=rows, numeric_neighbors=sorted(numeric_neighbors, key=lambda p:p["luma_mae"]), unknown=sum(r["filename_group"] is None for r in rows),
                            shared_filename_groups=sorted(mixed), adjacent_cross_split_pairs=neighbors,
                            group_source="Inferred from prefix preceding final numeric field; video IDs unverified."))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("output", type=Path)
    audit(cli.parse_args().output)
