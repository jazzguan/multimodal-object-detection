"""Pixel-aligned two-image input for CP16b."""
import numpy as np
from PIL import Image, ImageOps


def packed_prompt(query):
    return ("Image 1 is RGB. Image 2 is a pixel-aligned sensor image with "
            "R = infrared, G = normalized depth, B = depth-valid mask. " + query)


def depth_channels(raw, size):
    valid = raw > 0
    values = raw[valid]
    depth = np.zeros(raw.shape, dtype=np.uint8)
    if values.size:
        lo, hi = np.percentile(values, [1, 99])
        # Flat depth still has a valid, nonzero code.
        scaled = (values.astype(np.float32) - float(lo)) / (float(hi-lo) or 1.)
        depth[valid] = 1 + np.rint(254 * scaled.clip(0, 1)).astype(np.uint8)
    mask = valid.astype(np.uint8) * 255
    return tuple(Image.fromarray(a).resize(size, Image.Resampling.NEAREST)
                 for a in (depth, mask))


def bounded(size, edge):
    scale = min(1., edge / max(size))
    return tuple(max(1, round(d * scale)) for d in size)


def packed_views(paths, edge, sensor_edge):
    with Image.open(paths[0]) as rgb, Image.open(paths[1]) as ir, Image.open(paths[2]) as depth:
        if rgb.size != ir.size or rgb.size != depth.size:
            raise ValueError(f"Unaligned inputs {paths}")
        # Official 360p JPEGs only supply a decoded 8-bit grayscale signal.
        if depth.mode in ("RGB", "L") and depth.format == "JPEG":
            raw = np.asarray(depth.convert("L"))
        elif depth.mode.startswith("I"):
            raw = np.asarray(depth)
        else:
            raise ValueError(f"Unexpected depth format {depth.mode} {paths[2]}")
        size = bounded(rgb.size, sensor_edge)
        red = ir.convert("L").resize(size, Image.Resampling.BILINEAR)
        sensor = Image.merge("RGB", (red, *depth_channels(raw, size)))
        return [rgb.convert("RGB").resize(bounded(rgb.size, edge), Image.Resampling.BILINEAR), sensor]


def flip_pair(views, boxes):
    return ([ImageOps.mirror(im) for im in views],
            [[c, 1-x, y, w, h] for c, x, y, w, h in boxes])


def packed_sample(row, edge, sensor_edge, rng):
    from pathlib import Path
    from data import _read_labels
    from sft_data import format_boxes

    views = packed_views(row["images"], edge, sensor_edge)
    rgb = Path(row["images"][0])
    boxes = _read_labels(rgb.parent.parent / "labels" / (rgb.stem + ".txt")).tolist()
    if rng.random() < .5:
        views, boxes = flip_pair(views, boxes)
    return views, format_boxes(boxes)


def promote(score, errors, truncated):
    return .45 <= score <= 1. and errors == truncated == 0
