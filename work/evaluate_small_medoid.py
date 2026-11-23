"""Test confidence-weighted medoid geometry for small clusters on the locked ensemble."""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch
from transformers import RTDetrV2Config, RTDetrV2ForObjectDetection, RTDetrImageProcessor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
WORK = ROOT / "work"

import ensemble
from auto_pipeline import BASE_MEMBERS, load_members, scaled
from goal_candidate import SMALL_AREA, scene_folds, score, small_box_coverage, use_small_boxes
from rtdetr_trial import RGBDetailBackbone, predict

CACHE = WORK / "fusion-geometry-cache"
DETAIL = WORK / "rtdetr-detail-640-goal-v1" / "epoch1.pt"
EDGE = WORK / "ecdet-s-trial-v1" / "run" / "best.pth"
OUT = WORK / "audit-small-medoid-v1.json"
SUMMARY = WORK / "audit-small-medoid-v1.summary.json"


def load_raw_predictions(device):
    CACHE.mkdir(exist_ok=True)
    detail_cache = CACHE / "rtdetr-detail-e1-640-val.json"
    if detail_cache.exists():
        detail = json.loads(detail_cache.read_text(encoding="utf-8"))
    else:
        config = RTDetrV2Config.from_pretrained(
            WORK / "external" / "rtdetr-v2-r18", local_files_only=True,
            id2label=dict(enumerate(__import__("competition").NAMES)),
            label2id={name: index for index, name in enumerate(__import__("competition").NAMES)},
            num_labels=len(__import__("competition").NAMES),
        )
        model = RTDetrV2ForObjectDetection(config)
        model.model.backbone = RGBDetailBackbone(model.model.backbone)
        state = torch.load(DETAIL, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        processor = RTDetrImageProcessor.from_pretrained(
            WORK / "external" / "rtdetr-v2-r18", local_files_only=True,
            size={"height": 640, "width": 640},
        )
        detail = predict(model.to(device), processor, "val", device, benchmark=True)
        detail_cache.write_text(json.dumps(detail, separators=(",", ":")), encoding="utf-8")

    edge_cache = CACHE / "edgecrafter-best-640-val.json"
    if edge_cache.exists():
        edge = json.loads(edge_cache.read_text(encoding="utf-8"))
    else:
        from evaluate_edgecrafter_trial import predict as predict_edge
        options = SimpleNamespace(
            upstream=WORK / "external" / "EdgeCrafter",
            config=WORK / "ecdet-s-trial-v1" / "config.yml",
            checkpoint=EDGE, device=str(device), limit=None,
        )
        edge = predict_edge(options, "val")
        edge_cache.write_text(json.dumps(edge, separators=(",", ":")), encoding="utf-8")
    return detail, edge


def fuse_medoid(models, threshold=0.75):
    """Reproduce WBF clustering/scores, selecting a weighted medoid for small boxes."""
    output = {}
    for name in models[0]:
        by_class = defaultdict(list)
        for model in models:
            for row in model[name]:
                if row[5] >= 0.001:
                    by_class[int(row[0])].append(row)
        merged = []
        for cls, boxes in by_class.items():
            boxes.sort(key=lambda row: row[5], reverse=True)
            clusters = []
            for row in boxes:
                box = np.array(row[1:5], dtype=float)
                confidence = float(row[5])
                if clusters:
                    overlaps = ensemble.iou(box, np.stack([cluster["box"] for cluster in clusters]))
                    best = int(np.argmax(overlaps))
                else:
                    best = -1
                if best >= 0 and overlaps[best] >= threshold:
                    cluster = clusters[best]
                    cluster["weighted"] += box * confidence
                    cluster["score_sum"] += confidence
                    cluster["box"] = cluster["weighted"] / cluster["score_sum"]
                    cluster["members"].append((box, confidence))
                else:
                    clusters.append({"weighted": box * confidence, "score_sum": confidence,
                                     "box": box, "members": [(box, confidence)]})
            for cluster in clusters:
                box = cluster["box"]
                area = (box[2] - box[0]) * (box[3] - box[1])
                members = cluster["members"]
                if area <= SMALL_AREA and len(members) > 1:
                    boxes_array = np.stack([member[0] for member in members])
                    weights = np.asarray([member[1] for member in members])
                    affinity = np.zeros(len(members))
                    for index, candidate in enumerate(boxes_array):
                        affinity[index] = float(np.dot(weights, ensemble.iou(candidate, boxes_array)))
                    box = boxes_array[int(np.argmax(affinity))]
                fused_score = min(1.0, cluster["score_sum"] / len(models))
                merged.append([cls, *box.tolist(), fused_score])
        merged.sort(key=lambda row: row[5], reverse=True)
        output[name] = merged[:100]
    return output


def metrics(prediction, truth, halves):
    values = [ensemble.average_precision({key: prediction[key] for key in subset}, subset)[0]
              for subset in (truth, *halves)]
    coverage = small_box_coverage(prediction, truth)
    return {"val": values[0], "A": values[1], "B": values[2], "coverage": coverage}


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    detail, edge = load_raw_predictions(device)
    base = load_members("val", str(device).replace("cuda:", ""))
    original, size = base["y11s1152"]
    updated = ensemble.predictions(WORK / "runs" / "local-yolo11m-960-goal-v1" / "weights" / "best.pt",
                                   "val", size, str(device).replace("cuda:", ""))
    base["y11s1152"] = (use_small_boxes(original, updated), size)
    base["26m960"] = (ensemble.predictions(WORK / "runs" / "local-26l-960-ft-v1" / "weights" / "best.pt",
                                           "val", 960, str(device).replace("cuda:", "")), 960)
    weight = next(weight for tag, _, _, weight, _ in BASE_MEMBERS if tag == "p2_960")
    edge = scaled(edge, weight)
    edge = use_small_boxes(edge, base["p2_960"][0])
    base["p2_960"] = (edge, 640)
    detail = use_small_boxes(base["fr768"][0], detail)
    items = [detail if tag == "fr768" else prediction for tag, (prediction, _) in base.items()]

    reference = ensemble.fuse(items, 0.75)
    medoid = fuse_medoid(items, 0.75)
    truth = ensemble.labels()
    halves = scene_folds(truth)
    saved_reference = json.loads((WORK / "audit-51965-640.json").read_text(encoding="utf-8"))
    reference_score = metrics(reference, truth, halves)
    saved_score = metrics(saved_reference, truth, halves)
    medoid_score = metrics(medoid, truth, halves)
    print("reference", score(reference, truth, halves), reference_score["coverage"], flush=True)
    print("saved_reference", score(saved_reference, truth, halves), saved_score["coverage"], flush=True)
    print("small_medoid", score(medoid, truth, halves), medoid_score["coverage"], flush=True)
    OUT.write_text(json.dumps(medoid, separators=(",", ":")), encoding="utf-8")
    summary = {
        "hypothesis": "Weighted averaging blurs small-box boundaries; a confidence-weighted medoid preserves an observed boundary without changing clusters, scores, members, weights, or thresholds.",
        "reference": reference_score,
        "saved_reference": saved_score,
        "small_medoid": medoid_score,
        "delta": {key: medoid_score[key] - reference_score[key] for key in ("val", "A", "B")},
        "prediction_output": str(OUT),
        "test_inference_performed": False,
    }
    SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["delta"], indent=2), flush=True)


if __name__ == "__main__":
    main()
