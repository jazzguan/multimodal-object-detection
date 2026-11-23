"""Per-class error analysis for the winning three-model ensemble.

Loads the cached validation predictions (YOLO11s, YOLO26s, Faster R-CNN @960),
fuses them with the submitted IoU 0.75 rule, then breaks errors down by class,
object size, scene prefix, and detection type (TP / localization / class /
duplicate / background / miss).

Run: D:\\NN\\.venv\\Scripts\\python.exe work/error_analysis.py
Writes work/error-analysis.json and work/error-analysis.md.
"""

from __future__ import annotations

import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "baseline"))
os.environ["MMD_LABEL_DIR"] = "labels_clean"
os.environ["YOLO_AUTOINSTALL"] = "False"

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from competition import NAMES, WORK  # noqa: E402
from ensemble import average_precision, fuse, iou, labels, predictions  # noqa: E402

W = {
    "yolo11s": WORK / "runs" / "rgbdt-s-960-v1" / "weights" / "best.pt",
    "yolo26s": WORK / "runs" / "rgbdt-yolo26s-960-v1" / "weights" / "best.pt",
    "faster_rcnn": WORK / "runs" / "rgbdt-faster-rcnn-768-pilot" / "weights" / "best.pt",
}
FUSION_IOU = 0.75
CONF_OP = 0.25  # operating point for the error taxonomy


def load_models() -> dict[str, dict]:
    out = {}
    for name, weights in W.items():
        out[name] = predictions(weights, "val", 960, "cpu", faster_rcnn=(name == "faster_rcnn"))
    return out


def iou_xyxy(a, b):
    return iou(a, b) if len(b) else np.empty(0)


def classify(pred: dict, gt: dict, sizes: dict, conf_thr: float = CONF_OP):
    """TIDE-style error taxonomy, greedy matching by descending score."""
    stats = {c: Counter() for c in range(len(NAMES))}
    ious_tp = []
    per_image = defaultdict(lambda: Counter())
    for stem, gt_classes in gt.items():
        gt_boxes = {c: boxes for c, boxes in gt_classes.items()}
        matched = {c: np.zeros(len(boxes), dtype=bool) for c, boxes in gt_boxes.items()}
        rows = sorted(pred[stem], key=lambda r: -r[5])
        for row in rows:
            cls = int(row[0])
            box = np.array(row[1:5], dtype=float)
            conf = float(row[5])
            stats[cls]["pred_all"] += 1
            if conf < conf_thr:
                continue
            stats[cls]["pred"] += 1
            best_iou, best_idx = -1.0, -1
            same = gt_boxes.get(cls)
            if same is not None and len(same):
                ov = iou_xyxy(box, same)
                best_idx = int(np.argmax(ov))
                best_iou = float(ov[best_idx])
            if best_iou >= 0.5 and not matched[cls][best_idx]:
                matched[cls][best_idx] = True
                stats[cls]["tp"] += 1
                ious_tp.append(best_iou)
                per_image[stem]["tp"] += 1
                continue
            # duplicate of an already matched box
            if best_iou >= 0.5 and matched[cls][best_idx]:
                stats[cls]["dup"] += 1
                per_image[stem]["dup"] += 1
                continue
            # best overlap with any other class
            other_best = 0.0
            for c, boxes in gt_boxes.items():
                if c == cls or not len(boxes):
                    continue
                other_best = max(other_best, float(np.max(iou_xyxy(box, boxes)))
                                 if len(iou_xyxy(box, boxes)) else 0.0)
            if other_best >= 0.5:
                stats[cls]["cls"] += 1
                per_image[stem]["cls"] += 1
            elif max(best_iou, other_best) >= 0.1:
                stats[cls]["loc"] += 1
                per_image[stem]["loc"] += 1
            else:
                stats[cls]["bg"] += 1
                per_image[stem]["bg"] += 1
        for c, boxes in gt_boxes.items():
            unmatched = int((~matched[c]).sum())
            stats[c]["gt"] += len(boxes)
            stats[c]["miss"] += unmatched
            if unmatched:
                per_image[stem]["miss"] += unmatched
    return stats, ious_tp, per_image


def bucket(area: float) -> str:
    if area < 32 * 32:
        return "small"
    if area < 96 * 96:
        return "medium"
    return "large"


def prefix(stem: str) -> str:
    parts = stem.split("_")
    return parts[0] if len(parts) > 1 else stem[:3]


def main() -> None:
    models = load_models()
    truth = labels()
    fused = fuse([models["yolo11s"], models["yolo26s"], models["faster_rcnn"]], FUSION_IOU)

    sizes = {}
    val_paths = [Path(x) for x in (WORK / "splits" / "val.txt").read_text(encoding="utf-8").splitlines() if x]
    for p in val_paths:
        with Image.open(p) as im:
            sizes[p.stem] = im.size  # (w, h)

    # AP per class for fused and each single model
    ap = {}
    for tag, pred in [("fused", fused)] + list(models.items()):
        mean, cls_ap = average_precision(pred, truth)
        ap[tag] = {"map": mean, "per_class": [None if np.isnan(x) else round(float(x), 4) for x in cls_ap]}

    stats, ious_tp, per_image = classify(fused, truth, sizes)

    # size distribution of ground truth and misses
    size_stats = {c: Counter() for c in range(len(NAMES))}
    for stem, cls_boxes in truth.items():
        w, h = sizes[stem]
        for c, boxes in cls_boxes.items():
            for b in boxes:
                area = (b[2] - b[0]) * w * (b[3] - b[1]) * h
                size_stats[c][bucket(area)] += 1

    # recall per class and size bucket (fused, conf>=0.25, IoU>=0.5)
    rec = {}
    for c in range(len(NAMES)):
        matched = {b: 0 for b in ("small", "medium", "large")}
        total = {b: 0 for b in ("small", "medium", "large")}
        for stem, cls_boxes in truth.items():
            if c not in cls_boxes:
                continue
            w, h = sizes[stem]
            gtb = cls_boxes[c]
            rows = [r for r in fused[stem] if int(r[0]) == c and r[5] >= CONF_OP]
            taken = np.zeros(len(gtb), dtype=bool)
            for r in sorted(rows, key=lambda x: -x[5]):
                ov = iou_xyxy(np.array(r[1:5]), gtb)
                ov[taken] = -1
                j = int(np.argmax(ov))
                if ov[j] >= 0.5:
                    taken[j] = True
            for j, b in enumerate(gtb):
                area = (b[2] - b[0]) * w * (b[3] - b[1]) * h
                bk = bucket(area)
                total[bk] += 1
                matched[bk] += int(taken[j])
        rec[NAMES[c]] = {bk: {"recall": round(matched[bk] / total[bk], 3) if total[bk] else None,
                              "gt": total[bk]} for bk in total}

    # scene grouping
    groups = defaultdict(lambda: {"images": 0, "gt": 0, "tp": 0})
    for stem in truth:
        g = groups[prefix(stem)]
        g["images"] += 1
        for c, boxes in truth[stem].items():
            g["gt"] += len(boxes)
        tp = sum(1 for r in fused[stem] if r[5] >= CONF_OP)
        g["tp"] += tp  # detections, not matched; refined below
    # per-group AP is not meaningful with 400 images, report box counts and mean score instead
    group_report = {}
    for g, v in groups.items():
        gt_counts = Counter()
        tp_counts = Counter()
        for stem in truth:
            if prefix(stem) != g:
                continue
            w, h = sizes[stem]
            for c, boxes in truth[stem].items():
                gt_counts[c] += len(boxes)
        group_report[g] = {"images": v["images"], "gt": v["gt"], "top_classes": dict(gt_counts.most_common(3))}

    worst = sorted(per_image.items(), key=lambda kv: -(kv[1].get("miss", 0) + kv[1].get("bg", 0) + kv[1].get("loc", 0) + kv[1].get("cls", 0)))[:15]

    # per-class comparison: fused vs best single
    gains = []
    for c in range(len(NAMES)):
        f = ap["fused"]["per_class"][c]
        singles = {n: ap[n]["per_class"][c] for n in models}
        best_name = max(singles, key=lambda n: singles[n] if singles[n] is not None else -1)
        b = singles[best_name]
        gains.append({"class": NAMES[c], "fused": f, "best_single": best_name,
                      "best_single_ap": b, "gain": round(f - b, 4)})

    result = {
        "fusion_iou": FUSION_IOU,
        "conf_op": CONF_OP,
        "map": {k: round(v["map"], 4) for k, v in ap.items()},
        "per_class_ap": {k: v["per_class"] for k, v in ap.items()},
        "taxonomy": {
            NAMES[c]: {k: stats[c][k] for k in ("gt", "tp", "miss", "loc", "cls", "dup", "bg", "pred", "pred_all")}
            for c in range(len(NAMES))
        },
        "size_gt": {NAMES[c]: dict(size_stats[c]) for c in range(len(NAMES))},
        "recall_by_size": rec,
        "scene_groups": group_report,
        "worst_images": [{"stem": s, **dict(v)} for s, v in worst],
        "tp_iou": {"median": round(float(np.median(ious_tp)), 3),
                   "share_ge_0.75": round(float(np.mean(np.array(ious_tp) >= 0.75)), 3),
                   "share_ge_0.9": round(float(np.mean(np.array(ious_tp) >= 0.9)), 3)},
        "fused_vs_best_single": gains,
    }

    (WORK / "error-analysis.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    # ---- markdown report ----
    lines = []
    lines.append("# 三模型融合（YOLO11s + YOLO26s + Faster R-CNN）误差分析\n")
    lines.append(f"验证集 400 组，融合 IoU {FUSION_IOU}，误差归类置信度阈值 {CONF_OP}，匹配 IoU 0.5。\n")
    lines.append(f"融合 mAP@50-95 = **{result['map']['fused']:.4f}**"
                 f"（单模型：YOLO11s {result['map']['yolo11s']:.4f}，"
                 f"YOLO26s {result['map']['yolo26s']:.4f}，Faster R-CNN {result['map']['faster_rcnn']:.4f}）\n")
    lines.append("## 1. 逐类 AP 与单模型对比\n")
    lines.append("| 类别 | GT 框 | 融合 AP | 最强单模型 | 单模型 AP | 融合增益 |")
    lines.append("|---|---:|---:|---|---:|---:|")
    tax = result["taxonomy"]
    for g in gains:
        lines.append(f"| {g['class']} | {tax[g['class']]['gt']} | {g['fused']:.3f} | "
                     f"{g['best_single']} | {g['best_single_ap']:.3f} | {g['gain']:+.3f} |")
    lines.append("\n## 2. 检测错误拆解（conf≥0.25）\n")
    lines.append("| 类别 | GT | TP | 漏检 | 定位误差 | 类别错分 | 重复框 | 背景误检 | 漏检率 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for c in range(len(NAMES)):
        s = tax[NAMES[c]]
        miss_rate = s["miss"] / s["gt"] if s["gt"] else 0
        lines.append(f"| {NAMES[c]} | {s['gt']} | {s['tp']} | {s['miss']} | {s['loc']} | {s['cls']} | {s['dup']} | {s['bg']} | {miss_rate:.1%} |")
    lines.append("\n合计：")
    tot_gt = sum(tax[n]["gt"] for n in NAMES)
    tot = {k: sum(tax[n][k] for n in NAMES) for k in ("tp", "miss", "loc", "cls", "dup", "bg")}
    lines.append(f"GT {tot_gt}，TP {tot['tp']}，漏检 {tot['miss']}（{tot['miss']/tot_gt:.1%}），"
                 f"定位误差 {tot['loc']}，类别错分 {tot['cls']}，重复 {tot['dup']}，背景误检 {tot['bg']}。\\n")
    lines.append("## 3. 按尺寸的召回率\n")
    lines.append("| 类别 | small | medium | large |")
    lines.append("|---|---|---|---|")
    for c in NAMES:
        r = rec[c]
        cells = []
        for bk in ("small", "medium", "large"):
            v = r[bk]
            cells.append(f"{v['recall']:.0%} ({v['gt']})" if v["recall"] is not None else "-")
        lines.append(f"| {c} | {cells[0]} | {cells[1]} | {cells[2]} |")
    lines.append(f"\nTP 的 IoU 中位数 {result['tp_iou']['median']:.3f}，"
                 f"IoU≥0.75 占 {result['tp_iou']['share_ge_0.75']:.1%}，"
                 f"IoU≥0.9 占 {result['tp_iou']['share_ge_0.9']:.1%}。\n")
    lines.append("## 4. 场景分组\n")
    lines.append("| 场景前缀 | 图像数 | GT 框 | 主要类别 |")
    lines.append("|---|---:|---:|---|")
    for g, v in sorted(group_report.items(), key=lambda kv: -kv[1]["gt"]):
        lines.append(f"| {g} | {v['images']} | {v['gt']} | {v['top_classes']} |")
    lines.append("\n## 5. 最差图像（漏检+各类误检最多）\n")
    lines.append("| 图像 | 漏检 | 定位 | 错分 | 重复 | 背景 |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for w in result["worst_images"]:
        lines.append(f"| {w['stem']} | {w.get('miss', 0)} | {w.get('loc', 0)} | {w.get('cls', 0)} | {w.get('dup', 0)} | {w.get('bg', 0)} |")
    (WORK / "error-analysis.md").write_text("\n".join(lines), encoding="utf-8")

    print(json.dumps({k: result[k] for k in ("map", "tp_iou")}, indent=2, ensure_ascii=False))
    print("wrote work/error-analysis.md and work/error-analysis.json")


if __name__ == "__main__":
    main()
