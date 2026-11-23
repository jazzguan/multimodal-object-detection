"""Adapt the public ConvNeXt-T Cascade detector to the fixed box-only split."""

import copy
import json
from pathlib import Path

import torch
from mmcv import Config
from mmcv.utils import import_modules_from_strings

from prepare_codetr_transfer import REPO, build_detector, map_classifier_rows, sha256


WORK = REPO.parent.parent
EXP = WORK / "cascade-convnext-t-896-v1"
SOURCE = EXP / "convnext-t-cascade-coco.pth"
TRANSFER = EXP / "convnext-t-cascade-12cls.pth"


def prepare_config():
    template = REPO / "configs/convnext/cascade_mask_rcnn_convnext-t_p4_w7_fpn_giou_4conv1f_fp16_ms-crop_3x_coco.py"
    cfg = Config.fromfile(str(template), import_custom_modules=False)
    locked = Config.fromfile(str(WORK / "codetr-swint3x-896-e8-v1/config.py"))
    cfg.custom_imports = dict(imports=["register_cascade_backbone"], allow_failed_imports=False)
    cfg.model.backbone.init_cfg = None
    cfg.model.backbone.drop_path_rate = 0.1
    cfg.model.roi_head.pop("mask_head", None)
    cfg.model.roi_head.pop("mask_roi_extractor", None)
    for head in cfg.model.roi_head.bbox_head:
        head.num_classes = 12
    cfg.model.test_cfg.rcnn.score_thr = 0.001
    cfg.data = copy.deepcopy(locked.data)
    cfg.optimizer = dict(type="AdamW", lr=0.0001, weight_decay=0.05,
                         paramwise_cfg=dict(custom_keys=dict(backbone=dict(lr_mult=0.1))))
    cfg.optimizer_config = dict(grad_clip=dict(max_norm=1.0, norm_type=2))
    cfg.lr_config = dict(policy="step", step=[3], warmup="linear", warmup_iters=250, warmup_ratio=0.001)
    cfg.runner = dict(type="EpochBasedRunner", max_epochs=4)
    for key in ("checkpoint_config", "evaluation", "log_config", "fp16", "seed", "device",
                "mp_start_method", "opencv_num_threads", "workflow"):
        cfg[key] = copy.deepcopy(locked[key])
    cfg.work_dir = (EXP / "run").as_posix()
    cfg.load_from = TRANSFER.as_posix()
    cfg.resume_from = None
    cfg.cudnn_benchmark = False
    return cfg


def main():
    cfg = prepare_config()
    import_modules_from_strings(**cfg.custom_imports)
    source_hash = sha256(SOURCE)
    if not source_hash.startswith("8F07C40B"):
        raise ValueError("Unexpected public checkpoint hash")
    torch.manual_seed(456)
    detector = build_detector(cfg.model)
    detector.init_weights()
    targets = detector.state_dict()
    source = torch.load(SOURCE, map_location="cpu", weights_only=True)["state_dict"]
    transferred, mapped = {}, []
    for key, target in targets.items():
        tensor = source[key]
        if tensor.shape == target.shape:
            transferred[key] = tensor
        elif key.startswith("roi_head.bbox_head.") and (".fc_cls." in key or ".fc_reg." in key):
            transferred[key] = map_classifier_rows(tensor, target, key)
            mapped.append(key)
        else:
            raise ValueError(f"Unexpected target tensor at {key}: {tensor.shape} -> {target.shape}")
    detector.load_state_dict(transferred, strict=True)
    report = {
        "source_sha256": source_hash,
        "model": "ConvNeXt-T + FPN + Cascade R-CNN",
        "transferred": len(transferred),
        "mapped_head_tensors": mapped,
        "roi_strides": cfg.model.roi_head.bbox_roi_extractor.featmap_strides,
        "cascade_positive_iou": [stage.assigner.pos_iou_thr for stage in cfg.model.train_cfg.rcnn],
    }
    for path in (TRANSFER, EXP / "config.py", EXP / "transfer-report.json"):
        if path.exists():
            raise FileExistsError(path)
    torch.save({"state_dict": transferred}, TRANSFER)
    cfg.dump(str(EXP / "config.py"))
    (EXP / "transfer-report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
