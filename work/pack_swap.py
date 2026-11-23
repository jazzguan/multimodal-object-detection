"""Pack a swap-config submission zip: base7 with 26m960 replaced by the new 26m@1152."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ensemble
from auto_pipeline import BASE_MEMBERS, scaled

NEW = Path(r"D:\NN\work\checkpoints\cloud-26m-1152-cont39-ep34-best.pt")

items = []
for tag, path, imgsz, weight, fr in BASE_MEMBERS:
    if tag == "26m960":
        items.append(scaled(ensemble.predictions(NEW, "test", 1152, "0"), 1.1))
        continue
    items.append(scaled(ensemble.predictions(path, "test", imgsz, "0", faster_rcnn=fr), weight))
fused = ensemble.fuse(items, 0.75)
target = Path(r"D:\NN\work\candidates\swap-26m1152-cont39-050664\results.zip")
target.parent.mkdir(parents=True, exist_ok=True)
ensemble.write_zip(fused, target)
print("ZIP", target, len(fused))
