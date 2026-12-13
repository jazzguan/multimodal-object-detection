"""Evaluate zero-shot Qwen detections and the mixed detector on identical held-out images."""
import argparse
import base64
import io
import json
import random
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Subset

from data import CLASS_NAMES, _read_labels, _scalar_plane, collate_batch
from main import atomic_output, load_model, open_dataset, validate
from metrics import evaluate_map

MODEL = "Qwen/Qwen3.8-27B-FP8"
PROMPT = (
    "These are three aligned views of one scene: visible, thermal infrared, and depth. "
    "Detect every instance of these categories, including small and partially visible objects: "
    + ", ".join(f"{i}={name}" for i, name in enumerate(CLASS_NAMES))
    + ". Seat includes chairs and benches; sign includes road signs and banners; "
    "bicycle includes electric two-wheelers; light includes street lamps. "
    "Report each object once across all views. Return only a JSON array of rows "
    "[class_id,xmin,ymin,xmax,ymax,confidence], with integer box corners relative "
    "to the entire image on a 0..1000 scale and confidence from 0 to 1. Use [] if empty."
)


def load_views(paths, long_edge=960, sensor_edge=None, crop=None, upscale_crop=False):
    images = []
    with Image.open(paths[0]) as rgb:
        original = rgb.size
    for i, path in enumerate(paths):
        with Image.open(path) as src:
            if src.size != original:
                raise ValueError(f"Unaligned image {path}")
            if crop is not None:
                src = src.crop(crop)
            edge = sensor_edge if i and sensor_edge else long_edge
            scale = edge / max(src.size)
            if crop is None or not upscale_crop:
                scale = min(1, scale)
            size = tuple(max(1, round(s * scale)) for s in src.size)
            if i or src.mode.startswith("I") or src.mode == "F":
                plane = _scalar_plane(src, size, depth=i == 2)
                img = Image.fromarray(np.uint8(plane * 255))
            else:
                img = src.convert("RGB").resize(size, Image.Resampling.BILINEAR)
            images.append(img)
    return images


def encode_images(images):
    content = []
    for img in images:
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        content.append({"type": "image_url", "image_url": {"url": uri}})
    return content


def encode_views(paths):
    return encode_images(load_views(paths))


def detect(paths):
    content = encode_views(paths) + [{"type": "text", "text": PROMPT}]
    payload = {"model": MODEL, "temperature": 0, "max_tokens": 4096,
               "chat_template_kwargs": {"enable_thinking": False},
               "messages": [{"role": "user", "content": content}]}
    request = urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions",
                                     data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as response:
        choice = json.load(response)["choices"][0]
    raw = choice["message"]["content"].strip()
    if choice["finish_reason"] != "stop":
        return [], raw, f"Incomplete response: {choice['finish_reason']}"
    try:
        predictions = parse_detections(raw)
    except (KeyError, TypeError, ValueError) as exc:
        return [], raw, str(exc)
    return predictions, raw, None


def parse_detections(raw):
    if raw.startswith("```") and raw.endswith("```"):
        raw = raw.split("\n", 1)[1][:-3].strip()
    predictions = []
    rows = json.loads(raw)
    if not isinstance(rows, list):
        raise ValueError(f"Expected a JSON array: {raw}")
    for row in rows:
        if isinstance(row, dict):
            if "bbox_2d" in row:
                cls = CLASS_NAMES.index(row["label"])
                x1, y1, x2, y2 = row["bbox_2d"]
            else:
                cls = row["class_id"]
                x1, y1, x2, y2 = (row[k] for k in ("xmin", "ymin", "xmax", "ymax"))
            score = row.get("confidence", 0.5)
        else:
            cls, x1, y1, x2, y2, score = [*row, 0.5] if len(row) == 5 else row
        if cls not in range(len(CLASS_NAMES)) or not 0 <= score <= 1:
            raise ValueError(f"Invalid detection: {raw}")
        if not (0 <= x1 < x2 <= 1000 and 0 <= y1 < y2 <= 1000):
            raise ValueError(f"Invalid coordinates: {raw}")
        predictions.append([cls, (x1+x2)/2000, (y1+y2)/2000,
                            (x2-x1)/1000, (y2-y1)/1000, score])
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("qwen-pilot.json"))
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = SimpleNamespace(weights="runs/quality-balanced/best.pt", device=device)
    model, meta = load_model(cfg)
    mirror, other = load_model(cfg, "runs/detector/best.pt")
    names = random.Random(args.seed).sample(sorted(meta["val_names"]), args.count)
    if not set(names).issubset(other["val_names"]):
        raise ValueError("Selected images must be held out by both detectors")
    data = open_dataset(Path("data/Train2000"), meta["image_size"], labeled=True)
    index = {name: i for i, name in enumerate(data.names)}
    indices = [index[name] for name in names]
    loader = DataLoader(Subset(data, indices), batch_size=1, collate_fn=collate_batch)
    baseline = validate(model, loader, device, meta["conf"], meta["iou"], mirror)
    del model, mirror
    torch.cuda.empty_cache()
    samples, targets = [], []
    for name, i in zip(names, indices):
        paths = data.samples[i]
        start = time.monotonic()
        predictions, raw, error = detect(paths[:3])
        seconds = time.monotonic() - start
        targets.append(_read_labels(paths[3]))
        samples.append(dict(name=name, predictions=predictions, raw=raw, error=error, seconds=seconds))
        print(f"{name}: {len(predictions)} detections in {seconds:.1f}s", flush=True)
    scores = evaluate_map([s["predictions"] for s in samples], targets)
    report = dict(model=MODEL, seed=args.seed, prompt=PROMPT, samples=samples,
                  qwen=scores, mixed_detector=baseline)
    with atomic_output(args.output) as tmp:
        Path(tmp).write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
