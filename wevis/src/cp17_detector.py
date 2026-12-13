"""Offline DEIMv2-L transfer, synchronized triplet transforms and CP20 decoding."""
import os
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")

from collections import defaultdict
from pathlib import Path
import random
import sys

import numpy as np
from PIL import Image
from safetensors.torch import load_file
import torch
from torch import nn
from torchvision.ops import batched_nms, box_convert

from data import _scalar_plane
from metrics import _valid_rows
from export_cp6_coco import read, save

ROOT = Path(__file__).resolve().parent
ASSETS = Path(os.environ.get("CP17_ASSETS", ROOT))
COCO = ASSETS / "coco"


class SensorAdapter(nn.Module):
    """Mirror two feature groups at initialization so their difference starts at zero."""
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.GroupNorm(4, 16), nn.SiLU(),
            nn.Conv2d(16, 16, 3, padding=1, groups=2), nn.GroupNorm(4, 16), nn.SiLU(),
        )
        self.project = nn.Conv2d(16, 3, 1, bias=False)
        with torch.no_grad():
            for conv in (self.features[0], self.features[3]):
                conv.weight[8:].copy_(conv.weight[:8])
                conv.bias[8:].copy_(conv.bias[:8])
            self.project.weight.zero_()

    def forward(self, sensors):
        features = self.features(sensors)
        # This fixed differential readout also supplies derivatives to both groups at step zero.
        return self.project(features) + (features[:, :3] - features[:, 8:11])


class Detector(nn.Module):
    def __init__(self, rgb, rgb_only):
        super().__init__()
        self.rgb = rgb
        self.rgb_only = rgb_only
        self.sensor = SensorAdapter()
        self.sensor.requires_grad_(not rgb_only)

    def forward(self, pixels, targets=None):
        rgb = pixels[:, :3]
        if not self.rgb_only:
            rgb = rgb + self.sensor(pixels[:, 3:])
        return self.rgb(rgb, targets)


def build(rgb_only):
    upstream = Path(os.environ.get("CP17_DEIM", ASSETS / "DEIMv2"))
    sys.path.insert(0, str(upstream))
    from engine.core import YAMLConfig
    arch = read(ASSETS / "pretrained/deim-l-config.json")
    arch["DINOv3STAs"]["weights_path"] = None
    arch["DEIMTransformer"]["eval_spatial_size"] = None
    cfg = YAMLConfig(str(upstream / "configs/deimv2/deimv2_dinov3_l_coco.yml"),
                     num_classes=12, remap_mscoco_category=False, eval_spatial_size=None, **arch)
    model = cfg.model
    state = load_file(str(ASSETS / "pretrained/deim-l.safetensors"))
    own = model.state_dict()
    transfer = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
    missing = model.load_state_dict(transfer, strict=False).missing_keys
    for key in missing:
        if key not in {"decoder.up", "decoder.reg_scale"} and not (
            key.startswith("decoder.") and ("score_head" in key or "denoising_class_embed" in key)
        ):
            raise ValueError(f"Missing pretrained parameter {key}")
    print(f"Transferred {len(transfer)} tensors from DEIMv2-L COCO", flush=True)
    return Detector(model, rgb_only), cfg.criterion


class Samples:
    def __init__(self, split, fold=0):
        if split == "test":
            records = read(COCO / "test_inference.json")
            self.items = [(n, p, []) for n, p in records.items()]
            return
        records = read(COCO / "train_triplets.json")
        doc = read(COCO / f"fold{fold}/{split}_coco.json")
        boxes = defaultdict(list)
        for ann in doc["annotations"]:
            boxes[ann["image_id"]].append(ann)
        self.items = []
        for im in doc["images"]:
            n = im["file_name"]
            w, h = im["width"], im["height"]
            labels = []
            for ann in boxes[im["id"]]:
                x, y, bw, bh = ann["bbox"]
                labels.append([ann["category_id"], (x+bw/2)/w, (y+bh/2)/h, bw/w, bh/h])
            self.items.append((n, records[n], labels))

    def __getitem__(self, i):
        return self.items[i]

    def __len__(self):
        return len(self.items)


def yolo_size(value):
    dims = tuple(map(int, value.lower().split("x")))
    if len(dims) not in (1, 2) or any(d <= 0 or d % 32 for d in dims):
        raise ValueError("Expected SIDE or WIDTHxHEIGHT aligned to 32")
    return dims[0] if len(dims) == 1 or dims[0] == dims[1] else dims


def dimensions(side):
    return (side, side) if isinstance(side, int) else side


def content_rect(paths, side, crop=None):
    """Integer raster geometry shared by triplets, labels and inverse decoding."""
    width, height = dimensions(side)
    if isinstance(side, int):
        return 0, 0, width, height
    w, h = paths["width"], paths["height"]
    if crop is not None:
        l, t, r, b = crop
        w, h = r-l, b-t
    scale = min(width/w, height/h)
    rw, rh = max(1, round(w*scale)), max(1, round(h*scale))
    return (width-rw)//2, (height-rh)//2, rw, rh


def fit_labels(gt, paths, side, crop=None):
    if isinstance(side, tuple):
        left, top, w, h = content_rect(paths, side, crop)
        gt[:, 1:] = (gt[:, 1:] * gt.new_tensor([w, h, w, h]) +
                     gt.new_tensor([left, top, 0, 0])) / gt.new_tensor(side * 2)


def pixels(paths, side, crop=None, yolo=False):
    left, top, w, h = content_rect(paths, side, crop)
    size = (w, h)

    def region(img):
        return img.crop(crop) if crop is not None else img

    with Image.open(paths["visible"]) as img:
        rgb = np.asarray(region(img).convert("RGB").resize(size, Image.Resampling.BILINEAR),
                         dtype=np.float32).transpose(2, 0, 1) / 255
    if not yolo:
        for channel, mean, std in zip(rgb, (.485, .456, .406), (.229, .224, .225)):
            channel -= mean
            channel /= std
    with Image.open(paths["infrared"]) as img:
        ir = _scalar_plane(region(img), size, depth=False)
    with Image.open(paths["depth"]) as img:
        depth_image = region(img)
        depth = _scalar_plane(depth_image, size, depth=True)
        raw = np.asarray(depth_image.resize(size, Image.Resampling.NEAREST))
        valid = np.any(raw != 0, axis=2) if raw.ndim == 3 else raw > 0
    sensors = np.stack((ir, depth * valid, valid)) * 2 - 1
    x = torch.from_numpy(np.concatenate((rgb, sensors)))
    width, height = dimensions(side)
    if size != (width, height):
        x = torch.nn.functional.pad(x, (left, width-w-left, top, height-h-top))
    return x


def mosaic(samples, side, yolo):
    width, height = dimensions(side)
    hw, hh = width//2, height//2
    half = hw if isinstance(side, int) else (hw, hh)
    canvas = torch.empty((6, height, width))
    labels = []
    for i, (_, paths, rows) in enumerate(samples):
        col, row = i % 2, i // 2
        canvas[:, row*hh:(row+1)*hh, col*hw:(col+1)*hw] = pixels(paths, half, yolo=yolo)
        gt = torch.tensor(rows, dtype=torch.float32).reshape(-1, 5)
        fit_labels(gt, paths, half)
        gt[:, 1:] *= .5
        gt[:, 1] += col*.5
        gt[:, 2] += row*.5
        labels.append(gt)
    return canvas, torch.cat(labels)


def batch(samples, side, augment=False, crop_prob=0., yolo=False, mosaic_prob=0., fixed_size=False):
    # Keep rectangular gates at their exact aspect ratio and pixel budget.
    if augment and not fixed_size and isinstance(side, int):
        side = random.choice([max(32, round(side * ratio / 32) * 32)
                              for ratio in (.8, .9, 1., 1.05)])
    tensors, targets = [], []
    for sample_index, (_, paths, rows) in enumerate(samples):
        gt = torch.tensor(rows, dtype=torch.float32).reshape(-1, 5)
        crop = None
        use_mosaic = augment and len(samples) >= 4 and random.random() < mosaic_prob
        if use_mosaic:
            others = random.sample([s for j, s in enumerate(samples) if j != sample_index], 3)
            x, gt = mosaic([samples[sample_index], *others], side, yolo)
        elif augment and random.random() < crop_prob:
            w, h = paths["width"], paths["height"]
            scale = random.uniform(.8, .98)
            cw, ch = max(1, round(w * scale)), max(1, round(h * scale))
            left, top = random.randint(0, w-cw), random.randint(0, h-ch)
            crop = (left, top, left+cw, top+ch)
            corners = box_convert(gt[:, 1:], "cxcywh", "xyxy")
            corners[:, ::2] = ((corners[:, ::2]*w-left)/cw).clamp(0, 1)
            corners[:, 1::2] = ((corners[:, 1::2]*h-top)/ch).clamp(0, 1)
            keep = (corners[:, 2:] > corners[:, :2]).all(1)
            gt = gt[keep]
            gt[:, 1:] = box_convert(corners[keep], "xyxy", "cxcywh")
        if not use_mosaic:
            x = pixels(paths, side, crop, yolo)
            fit_labels(gt, paths, side, crop)
        if augment:
            if random.random() < .5:
                x = x.flip(-1)
                gt[:, 1] = 1 - gt[:, 1]
            if random.random() < .15:
                x[3].zero_()
            if random.random() < .15:
                x[4:].zero_()
            if random.random() < .2:
                x[:3].mul_(random.uniform(.9, 1.1)).add_(random.uniform(-.05, .05))
                if yolo:
                    x[:3].clamp_(0, 1)
        tensors.append(x)
        targets.append(dict(labels=gt[:, 0].long(), boxes=gt[:, 1:].contiguous()))
    return torch.stack(tensors), targets


def decode(output, flipped):
    scores = output["pred_logits"].float().sigmoid()[0]
    values, index = scores.flatten().topk(min(300, scores.numel()))
    boxes = output["pred_boxes"][0, index // scores.shape[1]].float()
    corners = box_convert(boxes, "cxcywh", "xyxy").clamp(0, 1)
    if flipped:
        corners[:, [0, 2]] = 1 - corners[:, [2, 0]]
    return corners, values, index % scores.shape[1]


def _clusters(views, view_weights, threshold, pooled_tile=False):
    boxes, scores, labels = [np.concatenate([v[k] for v in views]) for k in range(3)]
    source = np.repeat(np.arange(len(views)), [len(v[1]) for v in views])
    weighted = scores * np.asarray(view_weights)[source]
    valid = (boxes[:, 2:] > boxes[:, :2]).all(1) & (scores > 0)
    for label in np.unique(labels[valid]):
        ids = np.flatnonzero(valid & (labels == label))
        centers = np.empty((len(ids), 4), dtype=np.float64)
        totals = np.zeros(len(ids))
        members = np.zeros((len(ids), len(views)), dtype=bool)
        n = 0
        for i in ids[np.argsort(-weighted[ids], kind="stable")]:
            box, weight, view = boxes[i], weighted[i], source[i]
            eligible = np.flatnonzero(~members[:n, view])
            if pooled_tile and len(eligible):
                touches_tile = members[eligible, -1] | (view == len(views)-1)
                group = centers[eligible]
                merged = group + (box-group) * (weight / (totals[eligible]+weight))[:, None]
                eligible = eligible[~touches_tile | (
                    ((group[:, 2:]-group[:, :2]).prod(1) <= .008) &
                    ((box[2:]-box[:2]).prod() <= .008) &
                    ((merged[:, 2:]-merged[:, :2]).prod(1) <= .008))]
            j = n
            if len(eligible):
                group = centers[eligible]
                overlap = np.maximum(0, np.minimum(group[:, 2:], box[2:]) -
                                     np.maximum(group[:, :2], box[:2])).prod(1)
                union = (group[:, 2:]-group[:, :2]).prod(1) + (box[2:]-box[:2]).prod() - overlap
                iou = overlap / np.maximum(union, 1e-20)
                best = iou.argmax()
                if iou[best] >= threshold:
                    j = eligible[best]
            totals[j] += weight
            members[j, view] = True
            if j == n:
                centers[j] = box
                n += 1
            else:
                centers[j] += (box - centers[j]) * weight / totals[j]
        yield from zip(centers[:n], totals[:n], np.repeat(label, n), members[:n])


def fuse(views, threshold=.65, *, yolo=False, tile_count=0, tile_weight=.5, tile_regions=None, limit=100):
    """Fuse entire-image views and one pooled small-object tile vote."""
    arrays = []
    for boxes, scores, labels in views:
        arrays.append(tuple(x.detach().cpu().numpy() for x in (boxes, scores, labels)))
        if not all(np.isfinite(x).all() for x in arrays[-1]):
            raise ValueError("Nonfinite detections")
    if len(views) == 1:
        boxes, scores, labels = views[0]
        order = (batched_nms(boxes, scores, labels, .65) if yolo else
                 scores.argsort(descending=True, stable=True))[:limit].cpu().numpy()
        b, s, c = arrays[0]
        selected = zip(b[order].astype(float), s[order], c[order])
    else:
        whole_count = len(views) - tile_count
        weights = [1.] * whole_count
        if tile_count:
            pooled = [item for item in _clusters(arrays[whole_count:], [1.] * tile_count, threshold)
                      if (item[0][2:] - item[0][:2]).prod() <= .008]
            arrays = arrays[:whole_count] + [(
                np.array([b for b, _, _, _ in pooled]).reshape(-1, 4),
                np.array([s / (members.sum() if tile_regions is None else covered_tiles(box, tile_regions))
                          for box, s, _, members in pooled]),
                np.array([c for _, _, c, _ in pooled], dtype=int))]
            weights.append(tile_weight)
        selected = []
        for box, total, label, members in _clusters(arrays, weights, threshold, pooled_tile=bool(tile_count)):
            small = (box[2:] - box[:2]).prod() <= .008
            denom = whole_count + (tile_weight if tile_count and small else 0.)
            selected.append((box, total / denom, label))
        selected = sorted(selected, key=lambda item: -item[1])[:limit]
    rows = []
    for (x, y, r, b), score, label in selected:
        rows.append([int(label), float((x+r)/2), float((y+b)/2),
                     float(r-x), float(b-y), float(score)])
    return rows


def tile_crops(w, h):
    cw, ch = (3*w+4)//5, (3*h+4)//5
    return [(x, y, x+cw, y+ch) for y in (0, h-ch) for x in (0, w-cw)]


def covered_tiles(box, regions):
    x, y = (box[:2] + box[2:]) * .5
    return sum(l <= x < r and t <= y < b for l, t, r, b in regions)


def seam_keep(boxes, crop, w, h, eps=.005):
    l, t, r, b = crop
    keep = torch.ones(len(boxes), dtype=torch.bool, device=boxes.device)
    if l > 0:
        keep &= boxes[:, 0] >= eps
    if t > 0:
        keep &= boxes[:, 1] >= eps
    if r < w:
        keep &= boxes[:, 2] <= 1 - eps
    if b < h:
        keep &= boxes[:, 3] <= 1 - eps
    return keep


@torch.inference_mode()
def image_views(model, paths, sizes, flip, device, sahi, bf16, fixed_seams=False):
    views = []
    yolo = hasattr(model, "decode_view")
    w, h = paths["width"], paths["height"]
    crops = [None]
    if sahi and w > 700:
        crops += tile_crops(w, h)
    for crop in crops:
        for size in sizes if crop is None else [max(sizes, key=lambda s: np.prod(dimensions(s)))]:
            x = pixels(paths, size, crop, yolo)[None].to(device)
            for mirror in ([False, True] if flip and crop is None else [False]):
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16 and torch.device(device).type == "cuda"):
                    out = model(x.flip(-1) if mirror else x)
                boxes, scores, labels = (model.decode_view(out, size, mirror, content_rect(paths, size, crop)) if yolo
                                         else decode(out, mirror))
                if crop is not None:
                    if fixed_seams:
                        keep = seam_keep(boxes, crop, w, h)
                        boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
                    l, t, r, b = crop
                    boxes[:, ::2] = (boxes[:, ::2]*(r-l)+l)/w
                    boxes[:, 1::2] = (boxes[:, 1::2]*(b-t)+t)/h
                    small = (boxes[:, 2:]-boxes[:, :2]).prod(1) <= .008
                    boxes, scores, labels = boxes[small], scores[small], labels[small]
                views.append((boxes, scores, labels))
    return views, len(crops)-1


def predict(model, samples, sizes, flip, device, sahi=False, iou_thr=.65, bf16=False):
    model.eval()
    yolo = hasattr(model, "decode_view")
    cache = {}
    for name, paths, _ in samples:
        views, tile_count = image_views(model, paths, sizes, flip, device, sahi, bf16)
        cache[Path(name).stem] = fuse(views, iou_thr, yolo=yolo, tile_count=tile_count)
    return cache


def write_cache(path, cache, samples, limit=100):
    expected = {Path(n).stem for n, _, _ in samples}
    if set(cache) != expected:
        raise ValueError("Prediction stems differ from requested split")
    for stem, rows in cache.items():
        arr = np.asarray(rows).reshape(-1, 6)
        if len(arr) > limit or not _valid_rows(arr, 12).all() or any(type(r[0]) is not int for r in rows):
            raise ValueError(f"Invalid prediction rows for {stem}")
        centers, half = arr[:, 1:3], arr[:, 3:5] / 2
        if (centers-half < -1e-8).any() or (centers+half > 1+1e-8).any():
            raise ValueError(f"Prediction outside image for {stem}")
    save(path, cache)
    if read(path) != cache:
        raise ValueError("Prediction cache round-trip mismatch")


def module_meta(family, rgb_only, sahi):
    return dict(module_id=f"cp17{family}" + ("-rgb" if rgb_only else "") + ("-sahi" if sahi else ""),
                paradigm="det_rgb_ext" if rgb_only else "det_trimodal",
                backbone_family="deimv2-l" if family == "a" else "yolo11x",
                split_alignment="cp6_fold0", score_type="detector_conf",
                area_gate_norm=None, skip_lowres=False)
