"""Val probe: full-member horizontal-flip TTA on top of the 7-member fusion."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import ensemble
from auto_pipeline import BASE_MEMBERS
from flip_tta import predict_flipped

def main():
    orig, flips, tags = [], [], []
    for tag, path, imgsz, weight, fr in BASE_MEMBERS:
        orig.append(ensemble.predictions(path, "val", imgsz, "0", faster_rcnn=fr))
        if not fr:
            flips.append(predict_flipped(path, "val", imgsz, "0"))
            tags.append(tag)
    truth = ensemble.labels()
    base = ensemble.average_precision(ensemble.fuse(orig, 0.75), truth)[0]
    full = ensemble.average_precision(ensemble.fuse(orig + flips, 0.75), truth)[0]
    flip_only = ensemble.average_precision(ensemble.fuse(flips, 0.75), truth)[0]
    print(json.dumps({"base7": round(base, 5), "base7_flipTTA": round(full, 5),
                      "flip_members_only": round(flip_only, 5), "flipped": tags}))

if __name__ == "__main__":
    main()
