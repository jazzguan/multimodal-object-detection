"""Audit and visualize shared coarse small-box errors in the 640/896 ensembles."""

from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work"
VAL = WORK / "splits-coco-goal" / "val.json"
OLD = WORK / "audit-51965-640.json"
NEW = WORK / "audit-51981-896.json"
OUT = WORK / "audit-shared-small-v1"
NAMES = ["person", "boat", "animal", "seat", "sign", "bicycle", "car", "ball", "light", "garbage can", "uav", "tricycle"]
SMALL_AREA = 0.0025


def best_iou(box, rows, cls):
    candidates = [row for row in rows if int(row[0]) == cls]
    if not candidates:
        return 0.0, None
    values = []
    for row in candidates:
        other = np.asarray(row[1:5], dtype=float)
        left = max(box[0], other[0])
        top = max(box[1], other[1])
        right = min(box[2], other[2])
        bottom = min(box[3], other[3])
        intersection = max(0.0, right - left) * max(0.0, bottom - top)
        union = (box[2] - box[0]) * (box[3] - box[1]) + (other[2] - other[0]) * (other[3] - other[1]) - intersection
        values.append(intersection / union if union > 0 else 0.0)
    index = int(np.argmax(values))
    return float(values[index]), candidates[index]


def geometry(gt, row):
    pred = np.asarray(row[1:5], dtype=float)
    gw, gh = gt[2] - gt[0], gt[3] - gt[1]
    pw, ph = pred[2] - pred[0], pred[3] - pred[1]
    return {
        "dx_over_gt_w": float(((pred[0] + pred[2] - gt[0] - gt[2]) / 2) / gw),
        "dy_over_gt_h": float(((pred[1] + pred[3] - gt[1] - gt[3]) / 2) / gh),
        "log_area_ratio": float(math.log(max(pw * ph, 1e-12) / (gw * gh))),
        "width_ratio": float(pw / gw),
        "height_ratio": float(ph / gh),
    }


def draw_crop(image, gt, old_row, new_row, crop, title):
    x0, y0, x1, y1 = crop
    crop_image = Image.fromarray(image[y0:y1, x0:x1]).convert("RGB")
    crop_image.thumbnail((360, 290), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (360, 330), "white")
    canvas.paste(crop_image, ((360 - crop_image.width) // 2, 28 + (290 - crop_image.height) // 2))
    draw = ImageDraw.Draw(canvas)
    draw.text((5, 5), title, fill="black")
    sx = crop_image.width / max(1, x1 - x0)
    sy = crop_image.height / max(1, y1 - y0)
    ox = (360 - crop_image.width) // 2
    oy = 28 + (290 - crop_image.height) // 2
    width, height = image.shape[1], image.shape[0]

    def box(row, color, width_px):
        if row is None:
            return
        if len(row) == 6:
            row = row[1:5]
        coords = [row[0] * width, row[1] * height, row[2] * width, row[3] * height]
        xy = [ox + (coords[0] - x0) * sx, oy + (coords[1] - y0) * sy,
              ox + (coords[2] - x0) * sx, oy + (coords[3] - y0) * sy]
        draw.rectangle(xy, outline=color, width=width_px)

    box(gt, (0, 220, 0), 3)
    box(old_row, (255, 40, 40), 2)
    box(new_row, (30, 80, 255), 2)
    return canvas


def spread(records, count):
    if len(records) <= count:
        return records
    indices = np.linspace(0, len(records) - 1, count).round().astype(int)
    return [records[int(index)] for index in indices]


def main():
    old = json.loads(OLD.read_text(encoding="utf-8"))
    new = json.loads(NEW.read_text(encoding="utf-8"))
    coco = json.loads(VAL.read_text(encoding="utf-8"))
    annotations = defaultdict(list)
    for row in coco["annotations"]:
        annotations[row["image_id"]].append(row)
    images = {row["id"]: row for row in coco["images"]}
    records = []
    other_class = 0
    no_overlap = 0
    shared_misses = 0
    for image_id, gt_rows in annotations.items():
        info = images[image_id]
        name = Path(info["file_name"]).stem
        width, height = float(info["width"]), float(info["height"])
        for gt_row in gt_rows:
            cls = int(gt_row["category_id"])
            x, y, w, h = map(float, gt_row["bbox"])
            gt = np.array([x / width, y / height, (x + w) / width, (y + h) / height])
            if (gt[2] - gt[0]) * (gt[3] - gt[1]) > SMALL_AREA:
                continue
            old_iou, old_row = best_iou(gt, old[name], cls)
            new_iou, new_row = best_iou(gt, new[name], cls)
            if old_iou >= 0.75 or new_iou >= 0.75:
                continue
            shared_misses += 1
            best = max(old_iou, new_iou)
            if best < 0.50:
                has_other = any(row[5] >= 0.001 for row in old[name] + new[name]
                                if best_iou(gt, [row], int(row[0]))[0] >= 0.50)
                if has_other:
                    other_class += 1
                else:
                    no_overlap += 1
                continue
            chosen = old_row if old_iou >= new_iou else new_row
            record = {
                "image": name,
                "file_name": info["file_name"],
                "class": cls,
                "class_name": NAMES[cls],
                "gt": gt.tolist(),
                "old_iou": old_iou,
                "new_iou": new_iou,
                "old_box": old_row,
                "new_box": new_row,
                "best_iou": best,
                **geometry(gt, chosen),
            }
            records.append(record)

    OUT.mkdir(exist_ok=True)
    (OUT / "coarse-records.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    summary = {
        "shared_misses_recomputed": shared_misses,
        "coarse": len(records),
        "no_overlap": no_overlap,
        "other_class": other_class,
        "by_class": {},
    }
    for cls in sorted({row["class"] for row in records}):
        rows = [row for row in records if row["class"] == cls]
        summary["by_class"][NAMES[cls]] = {
            "count": len(rows),
            "median_best_iou": float(np.median([row["best_iou"] for row in rows])),
            "median_dx_over_gt_w": float(np.median([row["dx_over_gt_w"] for row in rows])),
            "median_dy_over_gt_h": float(np.median([row["dy_over_gt_h"] for row in rows])),
            "median_log_area_ratio": float(np.median([row["log_area_ratio"] for row in rows])),
            "median_width_ratio": float(np.median([row["width_ratio"] for row in rows])),
            "median_height_ratio": float(np.median([row["height_ratio"] for row in rows])),
        }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    selected = []
    quotas = {"person": 8, "animal": 2, "car": 2, "bicycle": 1, "light": 1, "sign": 1, "seat": 1}
    for class_name, count in quotas.items():
        rows = [row for row in records if row["class_name"] == class_name]
        rows.sort(key=lambda row: (row["best_iou"], row["image"]))
        selected.extend(spread(rows, count))
    for sheet_index in range(0, len(selected), 4):
        sheet = Image.new("RGB", (1080, 1320), (235, 235, 235))
        for row_index, record in enumerate(selected[sheet_index:sheet_index + 4]):
            path = ROOT / "data" / "Train2000" / "visible" / record["file_name"]
            packed = cv2.imread(str(path).replace("visible", "infrared"), cv2.IMREAD_COLOR)
            visible_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
            depth_raw = cv2.imread(str(path).replace("visible", "depth"), cv2.IMREAD_UNCHANGED)
            if visible_bgr is None or packed is None or depth_raw is None:
                raise ValueError(f"Unable to read modalities for {path}")
            visible = cv2.cvtColor(visible_bgr, cv2.COLOR_BGR2RGB)
            infrared = cv2.cvtColor(packed, cv2.COLOR_BGR2RGB)
            if depth_raw.ndim == 3:
                depth_raw = cv2.cvtColor(depth_raw, cv2.COLOR_BGR2GRAY)
            valid = (depth_raw > 0) & (depth_raw <= 20000) if depth_raw.dtype == np.uint16 else depth_raw > 0
            depth = np.zeros(depth_raw.shape, dtype=np.uint8)
            if depth_raw.dtype == np.uint16:
                depth[valid] = (depth_raw[valid].astype(np.float32) * 255 / 20000).astype(np.uint8)
            else:
                depth = cv2.normalize(depth_raw, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            depth = np.repeat(depth[..., None], 3, axis=2)
            height, width = visible.shape[:2]
            gt = record["gt"]
            boxes = [gt]
            boxes.extend(row[1:5] for row in (record["old_box"], record["new_box"]) if row is not None)
            gx0 = min(row[0] for row in boxes) * width
            gy0 = min(row[1] for row in boxes) * height
            gx1 = max(row[2] for row in boxes) * width
            gy1 = max(row[3] for row in boxes) * height
            margin = max(24.0, 0.65 * max(gx1 - gx0, gy1 - gy0))
            crop = (max(0, int(gx0 - margin)), max(0, int(gy0 - margin)),
                    min(width, int(gx1 + margin)), min(height, int(gy1 + margin)))
            title = f"{record['image']} {record['class_name']} IoU {record['old_iou']:.2f}/{record['new_iou']:.2f} GT green old red new blue"
            for col, modality in enumerate((visible, infrared, depth)):
                tile = draw_crop(modality, gt, record["old_box"], record["new_box"], crop, title)
                sheet.paste(tile, (col * 360, row_index * 330))
        sheet.save(OUT / f"sheet-{sheet_index // 4 + 1}.jpg", quality=92)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"selected_examples={len(selected)} output={OUT}")


if __name__ == "__main__":
    main()
