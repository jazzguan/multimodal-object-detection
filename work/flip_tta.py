"""Horizontal-flip TTA probe: predict on mirrored copies of val/test, unflip boxes,
merge with cached originals and score with the unified protocol."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from PIL import Image

import ensemble
from competition import WORK
from ultralytics import YOLO


def flip_tree(split: str) -> Path:
    src = ensemble.files(split)
    root = WORK / f"flip_{split}"
    list_path = WORK / f"splits" / f"{split}_flip.txt"
    lines = []
    for p in src:
        rel = p.relative_to(p.parents[2])
        for img in (p,):
            for mod in ("visible", "infrared", "depth"):
                s = Path(str(p).replace("visible", mod))
                d = root / mod / p.name
                d.parent.mkdir(parents=True, exist_ok=True)
                if not d.exists():
                    Image.open(s).transpose(Image.FLIP_LEFT_RIGHT).save(d)
        lines.append(str(root / "visible" / p.name))
    list_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return list_path


def predict_flipped(weights: Path, split: str, imgsz: int, device: str) -> dict:
    list_path = flip_tree(split)
    key = f"{weights.stat().st_size}:{imgsz}:{split}:flip"
    import hashlib
    cache = WORK / "ensemble_cache" / ("flip_" + hashlib.sha256(key.encode()).hexdigest()[:16] + ".json")
    if cache.exists():
        print("Loaded", cache, flush=True)
        return json.loads(cache.read_text(encoding="utf-8"))
    model = YOLO(str(weights))
    res = model.predict(source=list_path.read_text(encoding="utf-8").splitlines(), stream=True,
                        imgsz=imgsz, batch=1, device=device, conf=0.001, iou=0.65,
                        max_det=100, verbose=False)
    data = {}
    for r in res:
        boxes = r.boxes
        st = Path(r.path).stem
        if boxes is None or not len(boxes):
            data[st] = []
            continue
        xy = boxes.xyxyn.cpu().numpy()
        cls = boxes.cls.cpu().numpy().astype(int)
        cf = boxes.conf.cpu().numpy()
        data[st] = [[int(c), float(1 - x2), float(y1), float(1 - x1), float(y2), float(p)]
                    for c, (x1, y1, x2, y2), p in zip(cls, xy, cf)]
    cache.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    print("Saved", cache, flush=True)
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--device", default="0")
    args = ap.parse_args()
    orig = ensemble.predictions(args.weights, "val", args.imgsz, args.device)
    flip = predict_flipped(args.weights, "val", args.imgsz, args.device)
    truth = ensemble.labels()
    single = ensemble.average_precision(orig, truth)[0]
    tta = ensemble.average_precision(ensemble.fuse([orig, flip], 0.75), truth)[0]
    print(json.dumps({"single": round(single, 5), "flip_tta": round(tta, 5),
                      "gain": round(tta - single, 5)}))


if __name__ == "__main__":
    main()
