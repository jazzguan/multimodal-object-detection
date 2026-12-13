"""Aligned image and label transformations for the official training triplets."""
import random
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from data import _read_labels
from sft_data import format_boxes
from tile_geometry import crop_grid, visible_labels
from vision_pilot import load_views


def labeled_views(row, edge, tile=None, sensor_edge=None):
    paths = [Path(p) for p in row["images"]]
    label = paths[0].parent.parent / "labels" / (paths[0].stem + ".txt")
    boxes = _read_labels(label).tolist()
    if tile is None:
        return load_views(paths, edge, sensor_edge), boxes
    overlap, min_vis, rng = tile
    with Image.open(paths[0]) as rgb:
        size = rgb.size
    region = rng.choice(crop_grid(size, overlap))
    return load_views(paths, edge, sensor_edge, crop=region, upscale_crop=True), visible_labels(boxes, size, region, min_vis)


def resample(i):
    return Image.Resampling.NEAREST if i == 2 else Image.Resampling.BILINEAR


def crop(views, boxes, rng):
    w, h = views[0].size
    scale = rng.uniform(0.75, 1.0)
    cw, ch = max(1, round(w*scale)), max(1, round(h*scale))
    dx, dy = rng.randint(0, w-cw), rng.randint(0, h-ch)
    def crop_view(im, index):
        iw, ih = im.size
        bounds = (round(dx*iw/w), round(dy*ih/h), round((dx+cw)*iw/w), round((dy+ch)*ih/h))
        return im.crop(bounds).resize(im.size, resample(index))
    views = [crop_view(im, i) for i, im in enumerate(views)]
    kept = []
    for cls, x, y, bw, bh in boxes:
        x1 = max(0, (x-bw/2)*w-dx)
        x2 = min(cw, (x+bw/2)*w-dx)
        y1 = max(0, (y-bh/2)*h-dy)
        y2 = min(ch, (y+bh/2)*h-dy)
        if x2-x1 >= 1 and y2-y1 >= 1:
            kept.append([cls, (x1+x2)/(2*cw), (y1+y2)/(2*ch), (x2-x1)/cw, (y2-y1)/ch])
    return views, kept


def mosaic(row, pool, edge, rng, sensor_edge=None):
    items = [labeled_views(r, edge, sensor_edge=sensor_edge) for r in [row, *rng.sample(pool, 3)]]
    w, h = items[0][0][0].size
    canvases = [Image.new(im.mode,im.size) for im in items[0][0]]
    out = []
    for k,(views,boxes) in enumerate(items):
        x0, x1 = ((0, w//2) if k%2==0 else (w//2,w))
        y0, y1 = ((0, h//2) if k<2 else (h//2,h))
        tw, th = x1-x0, y1-y0
        for i,im in enumerate(views):
            iw, ih = canvases[i].size
            left, right = (0, iw//2) if k%2==0 else (iw//2, iw)
            top, bottom = (0, ih//2) if k<2 else (ih//2, ih)
            canvases[i].paste(im.resize((right-left,bottom-top),resample(i)),(left,top))
        for cls,x,y,bw,bh in boxes:
            if bw*tw >= 1 and bh*th >= 1:
                out.append([cls,(x0+x*tw)/w,(y0+y*th)/h,bw*tw/w,bh*th/h])
    return canvases, out


def degrade(views, rng):
    sensor = rng.randrange(3)
    im = views[sensor]
    if sensor == 0:
        kind = rng.choice(("color","blur","gaussian","salt","cutout"))
    else:
        kind = rng.choice(("drop","cutout"))
    if kind == "color":
        im = ImageEnhance.Color(im).enhance(rng.uniform(0.45,1.55))
        im = ImageEnhance.Brightness(im).enhance(rng.uniform(0.7,1.3))
    elif kind == "blur":
        im = im.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.4,1.5)))
    elif kind in ("gaussian","salt"):
        prng = np.random.default_rng(rng.getrandbits(64))
        arr = np.array(im)
        if kind == "gaussian":
            arr = np.uint8(np.clip(arr+prng.normal(0,rng.uniform(3,12),size=arr.shape),0,255))
        else:
            mask = prng.random(arr.shape[:2])
            arr[mask<0.006] = 0
            arr[mask>0.994] = 255
        im = Image.fromarray(arr)
    elif kind == "drop":
        im = Image.new(im.mode, im.size)
    else:
        w,h = im.size
        dw,dh = max(1,int(w*rng.uniform(.1,.45))),max(1,int(h*rng.uniform(.1,.45)))
        x,y = rng.randint(0,w-dw),rng.randint(0,h-dh)
        im = im.copy()
        im.paste(0,(x,y,x+dw,y+dh))
    views[sensor] = im


@lru_cache(maxsize=1)
def sensor_colormaps():
    # RGB lookups for all 256 gray values from OpenCV Inferno (IR) and Turbo (depth).
    return np.load(Path(__file__).with_name("sensor_colormaps.npy"), allow_pickle=False)


def pseudocolor(views):
    palette = sensor_colormaps()
    colored = [views[0]]
    for i in (1,2):
        values = np.asarray(views[i].convert("L"))
        rgb = palette[i-1][values]
        if i == 2:
            rgb[values==0] = 0
        colored.append(Image.fromarray(rgb))
    return colored


def training_sample(row, pool, *, edge, operations, rng, tile_prob=0., tile_overlap=.25, tile_min_vis=.6, sensor_edge=None):
    if tile_prob and rng.random() < tile_prob:
        views, boxes = labeled_views(row, edge, (tile_overlap, tile_min_vis, rng), sensor_edge)
    elif "mosaic" in operations and rng.random() < 0.10:
        views, boxes = mosaic(row,pool,edge,rng,sensor_edge)
    else:
        views, boxes = labeled_views(row,edge,sensor_edge=sensor_edge)
    if ("geometry" in operations or "flip" in operations) and rng.random()<0.5:
        views = [ImageOps.mirror(im) for im in views]
        boxes = [[c,1-x,y,w,h] for c,x,y,w,h in boxes]
    if "geometry" in operations and rng.random()<0.5:
        views, boxes = crop(views,boxes,rng)
    if "noise" in operations and rng.random()<0.35:
        degrade(views,rng)
    return views, format_boxes(boxes)


def training_order(rows, oversample, seed):
    rng = random.Random(seed)
    if oversample:
        rare = ("tricycle","ball","boat","uav","garbage can")
        weights = [2 if any(f"<ref>{c}</ref><box><" in r["answer"] for c in rare) else 1 for r in rows]
        return rng.choices(range(len(rows)), weights=weights, k=len(rows))
    order = list(range(len(rows)))
    rng.shuffle(order)
    return order
