"""Read aligned PNG triplets and transform YOLO boxes with the images."""

import math
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


CLASS_NAMES = (
    "person", "boat", "animal", "seat", "sign", "bicycle", "car", "ball",
    "light", "garbage can", "uav", "tricycle",
)


def _index_files(directory, suffixes):
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"Missing directory: {directory}")
    files = {}
    for path in directory.iterdir():
        if path.is_file() and path.suffix.lower() in suffixes:
            key = path.stem.casefold()
            if key in files:
                raise ValueError(f"Ambiguous sample name: {path} and {files[key]}")
            files[key] = path
    return files


def _read_labels(path):
    """Read class, cx, cy, w, h in source coordinates and clip at image edges."""
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            cls, cx, cy, w, h = map(float, line.split())
            if not cls.is_integer() or not 0 <= cls < len(CLASS_NAMES):
                raise ValueError("class ID outside the 12 classes")
            if not all(math.isfinite(x) for x in (cx, cy, w, h)):
                raise ValueError("box values must be finite")
            if w <= 0 or h <= 0:
                raise ValueError("box must have positive area")
        except ValueError as exc:
            raise ValueError(f"{path}:{line_number}: {exc}") from exc
        left, right = max(0.0, cx - w / 2), min(1.0, cx + w / 2)
        top, bottom = max(0.0, cy - h / 2), min(1.0, cy + h / 2)
        if right <= left or bottom <= top:
            continue  # The annotated object is entirely outside the image.
        rows.append((cls, (left + right) / 2, (top + bottom) / 2, right - left, bottom - top))
    return torch.tensor(rows, dtype=torch.float32).reshape(-1, 5)


def _scalar_plane(image, size, depth):
    # Nearest-neighbor resampling preserves depth discontinuities and invalid zeros.
    resample = Image.Resampling.NEAREST if depth else Image.Resampling.BILINEAR
    if image.mode.startswith("I;16") or image.mode in ("I", "F"):
        raw = np.asarray(image, dtype=np.float32)
        stride = max(1, min(raw.shape) // 256)
        sample = raw[::stride, ::stride]
        if depth:
            sample = sample[sample > 0]
        if sample.size:
            low, high = np.percentile(sample, (1, 99))
        else:
            low, high = 0, 65535
        if high <= low:
            low, high = 0, 65535
        normalized = np.clip((raw - float(low)) / float(high - low), 0, 1)
        if depth:
            normalized[raw <= 0] = 0
        plane = Image.fromarray(normalized).resize(size, resample)
        return np.asarray(plane, dtype=np.float32)
    plane = image.convert("L").resize(size, resample)
    return np.asarray(plane, dtype=np.float32) / 255.0


def _augment_modalities(image):
    """Simulate a missing, occluded or noisy sensor while keeping the other two."""
    if random.random() < 0.3:
        rgb = image[:3]
        luminance = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
        rgb.lerp_(luminance.unsqueeze(0), random.uniform(-0.2, 0.3))
        rgb.mul_(random.uniform(0.75, 1.25)).add_(random.uniform(-0.08, 0.08)).clamp_(0, 1)
    if random.random() >= 0.35:
        return
    channel_group = random.choice((slice(0, 3), slice(3, 4), slice(4, 5)))
    sensor = image[channel_group]
    kind = random.randrange(3)
    if kind == 0:
        sensor.zero_()
    elif kind == 1:
        _, height, width = sensor.shape
        h = max(1, int(height * random.uniform(0.15, 0.55)))
        w = max(1, int(width * random.uniform(0.15, 0.55)))
        y, x = random.randint(0, height - h), random.randint(0, width - w)
        sensor[:, y:y + h, x:x + w] = 0
    else:
        noise = torch.randn_like(sensor)
        if channel_group.start == 4:
            noise.masked_fill_(sensor == 0, 0)
        sensor.add_(noise, alpha=random.uniform(0.04, 0.18)).clamp_(0, 1)


class TripletDataset(Dataset):
    """Flat modality directories with matching stems. An empty TXT is a valid label."""

    def __init__(self, rgb_dir, ir_dir, depth_dir, label_dir=None, image_size=640, augment=False):
        if not isinstance(image_size, int) or image_size < 32 or image_size % 32:
            raise ValueError("image_size must be a positive multiple of 32")
        self.image_size = image_size
        self.augment = augment
        image_suffixes = {".png", ".jpg", ".jpeg"}
        visible = _index_files(rgb_dir, image_suffixes)
        if not visible:
            raise ValueError(f"No supported images in {rgb_dir}")
        infrared = _index_files(ir_dir, image_suffixes)
        depth = _index_files(depth_dir, image_suffixes)
        labels = _index_files(label_dir, {".txt"}) if label_dir is not None else None
        for directory, files in ((ir_dir, infrared), (depth_dir, depth), (label_dir, labels)):
            if files is not None:
                missing = visible.keys() - files.keys()
                if missing:
                    raise FileNotFoundError(f"{directory} missing counterpart for {visible[min(missing)].name}")
        keys = sorted(visible)
        self.names = [visible[key].name for key in keys]
        self.samples = [(visible[k], infrared[k], depth[k], labels[k] if labels is not None else None)
                        for k in keys]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        rgb_path, ir_path, depth_path, label_path = self.samples[index]
        side = self.image_size
        with Image.open(rgb_path) as rgb, Image.open(ir_path) as ir, Image.open(depth_path) as depth:
            if rgb.size != ir.size or rgb.size != depth.size:
                raise ValueError(f"{rgb_path.name}: unaligned dimensions {rgb.size}, {ir.size}, {depth.size}")
            orig_w, orig_h = rgb.size
            scale = side / max(orig_w, orig_h)
            jitter = self.augment and random.random() < 0.5
            if jitter:
                scale *= random.uniform(0.75, 1.0)
            w, h = max(1, round(orig_w * scale)), max(1, round(orig_h * scale))
            size = (w, h)
            channels = np.empty((5, h, w), dtype=np.float32)
            if rgb.mode.startswith("I;16") or rgb.mode in ("I", "F"):
                channels[:3] = _scalar_plane(rgb, size, depth=False)
            else:
                visible = rgb.convert("RGB").resize(size, Image.Resampling.BILINEAR)
                channels[:3] = np.asarray(visible, dtype=np.float32).transpose(2, 0, 1) / 255.0
            channels[3] = _scalar_plane(ir, size, depth=False)
            channels[4] = _scalar_plane(depth, size, depth=True)
        image = torch.from_numpy(channels)
        labels = _read_labels(label_path) if label_path is not None else torch.empty((0, 5), dtype=torch.float32)
        flipped = self.augment and random.random() < 0.5
        if flipped:
            image = image.flip(-1)
            labels[:, 1] = 1 - labels[:, 1]
        if self.augment:
            _augment_modalities(image)
        x, y = (side - w) // 2, (side - h) // 2
        if jitter:
            x, y = random.randint(0, side - w), random.randint(0, side - h)
        canvas = torch.zeros((5, side, side), dtype=torch.float32)
        canvas[:, y:y + h, x:x + w] = image
        labels[:, 1] = (labels[:, 1] * w + x) / side
        labels[:, 2] = (labels[:, 2] * h + y) / side
        labels[:, 3] *= w / side
        labels[:, 4] *= h / side
        meta = dict(name=rgb_path.stem, size=side, width=w, height=h, left=x, top=y, flipped=flipped)
        return canvas, labels, meta


def collate_batch(samples):
    images, targets, metas = zip(*samples)
    return torch.stack(images), list(targets), list(metas)


def restore_predictions(rows, meta):
    """Undo letterboxing/flip and remove boxes lying entirely in the padding."""
    result = rows.clone()
    if not len(result):
        return result
    side, w, h = meta["size"], meta["width"], meta["height"]
    cx, cy, bw, bh = result[:, 1:5].unbind(1)
    left = (((cx - bw / 2) * side - meta["left"]) / w).clamp(0, 1)
    right = (((cx + bw / 2) * side - meta["left"]) / w).clamp(0, 1)
    top = (((cy - bh / 2) * side - meta["top"]) / h).clamp(0, 1)
    bottom = (((cy + bh / 2) * side - meta["top"]) / h).clamp(0, 1)
    valid = torch.isfinite(result).all(1) & (right > left) & (bottom > top)
    center_x = (left + right) / 2
    result[:, 1] = 1 - center_x if meta["flipped"] else center_x
    result[:, 2] = (top + bottom) / 2
    result[:, 3] = right - left
    result[:, 4] = bottom - top
    return result[valid]
