"""Adapt the official Salience-DETR ConvNeXt-L checkpoint and check a real batch."""

import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

from PIL import Image
import torch
from torchvision.transforms import functional as F

ROOT = Path(__file__).resolve().parent.parent
UPSTREAM = ROOT / "work/external/Salience-DETR"
CLASSES = 12
COCO_ROWS = {0: 1, 1: 9, 5: 2, 6: 3, 7: 37}


def build_model(checkpoint):
    sys.path.insert(0, str(UPSTREAM))
    from models.backbones import convnext

    source = UPSTREAM / "configs/salience_detr/salience_detr_convnext_l_800_1333.py"
    config = source.read_text(encoding="utf-8")
    if config.count("num_classes = 91") != 1:
        raise ValueError("Unexpected upstream class declaration")
    config = config.replace("num_classes = 91", f"num_classes = {CLASSES}")
    config = config.replace("min_size=800", "min_size=896").replace("max_size=1333", "max_size=896")
    models = {}
    # The complete detector checkpoint supplies the backbone weights as well.
    with patch.object(convnext, "load_checkpoint", return_value=None):
        exec(compile(config, str(source), "exec"), models)
    model = models["model"]
    source_weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if "model" in source_weights:
        source_weights = source_weights["model"]
    target = model.state_dict()
    if set(target) - set(source_weights):
        raise ValueError(f"Missing checkpoint keys: {sorted(set(target) - set(source_weights))}")
    transferred = []
    for key, value in target.items():
        original = source_weights[key]
        if value.shape == original.shape:
            target[key] = original
            continue
        if (value.shape[1:] != original.shape[1:] or
                (value.shape[0], original.shape[0]) not in ((12, 91), (13, 92))):
            raise ValueError(f"Unexpected checkpoint shape mismatch at {key}: {value.shape}, {original.shape}")
        for new_id, coco_id in COCO_ROWS.items():
            value[new_id].copy_(original[coco_id])
        if value.shape[0] == 13:
            value[-1].copy_(original[-1])
        transferred.append(key)
    model.load_state_dict(target, strict=True)
    model.backbone.requires_grad_(False)
    model.postprocessor.select_box_nums_for_evaluation = 100
    print(f"Loaded {len(target)} keys; adapted classification tensors: {transferred}", flush=True)
    return model


def real_sample():
    source = ROOT / "work/splits-coco-goal/train.json"
    data = json.loads(source.read_text(encoding="utf-8"))
    entries = {}
    for row in data["annotations"]:
        entries.setdefault(row["image_id"], []).append(row)
    record = next(row for row in data["images"] if len(entries.get(row["id"], ())) >= 4)
    path = ROOT / "data/Train2000/visible" / record["file_name"]
    with Image.open(path) as opened:
        image = F.pil_to_tensor(opened.convert("RGB"))
    height, width = image.shape[-2:]
    ratio = 896 / max(height, width)
    resized = (int(height * ratio), int(width * ratio))
    labels = []
    boxes = []
    for item in entries[record["id"]]:
        x, y, w, h = item["bbox"]
        boxes.append([x, y, x + w, y + h])
        labels.append(item["category_id"])
    target = {"boxes": torch.tensor(boxes) * torch.tensor([resized[1] / width, resized[0] / height] * 2),
              "labels": torch.tensor(labels, dtype=torch.long)}
    return image, resized, target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(456)
    model = build_model(args.checkpoint).cuda()
    image, resized, targets = real_sample()
    training = F.normalize(F.resize(image, list(resized), antialias=True).float() / 255,
                           (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)).cuda()
    model.train()
    model.backbone.eval()
    torch.cuda.reset_peak_memory_stats()
    predictions = model([training], [{name: value.cuda() for name, value in targets.items()}])
    loss = sum(predictions.values())
    if not predictions or not torch.isfinite(loss):
        raise RuntimeError("Non-finite or missing training loss")
    loss.backward()
    grads = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    if not grads or not all(torch.isfinite(gradient).all() for gradient in grads):
        raise RuntimeError("Non-finite or missing Salience gradients")
    model.eval()
    with torch.inference_mode():
        result = model([image.cuda()])[0]
    if not torch.isfinite(result["boxes"]).all() or int(result["labels"].max()) >= CLASSES:
        raise RuntimeError("Invalid evaluation predictions")
    peak = torch.cuda.max_memory_allocated() // 2**20
    print(f"Salience preflight passed: loss={float(loss):.5f}; gradients={len(grads)}; "
          f"boxes={len(result['labels'])}; peak_allocated_MiB={peak}", flush=True)


if __name__ == "__main__":
    main()
