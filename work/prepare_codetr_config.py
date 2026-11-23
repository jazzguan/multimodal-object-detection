from pathlib import Path

from mmcv import Config

REPO = Path(r"D:\NN\work\external\Co-DETR")
EXP = Path(r"D:\NN\work\codetr-swint3x-896-e8-v1")
BASE = REPO / "projects/configs/co_deformable_detr/co_deformable_detr_swin_tiny_3x_coco.py"
CLASSES = (
    "person", "boat", "animal", "seat", "sign", "bicycle",
    "car", "ball", "light", "garbage can", "uav", "tricycle",
)

cfg = Config.fromfile(str(BASE))
cfg.model.backbone.pretrained = None
cfg.model.backbone.use_checkpoint = True
cfg.model.eval_module = "detr"
cfg.model.query_head.num_classes = len(CLASSES)
for head in cfg.model.roi_head:
    if head and head.get("bbox_head") is not None:
        head.bbox_head.num_classes = len(CLASSES)
for head in cfg.model.bbox_head:
    if head:
        head.num_classes = len(CLASSES)

img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53],
    std=[58.395, 57.12, 57.375],
    to_rgb=True,
)
train_pipeline = [
    dict(type="LoadImageFromFile"),
    dict(type="LoadAnnotations", with_bbox=True),
    dict(type="Resize", img_scale=(896, 896), keep_ratio=True),
    dict(type="RandomFlip", flip_ratio=0.5),
    dict(type="Normalize", **img_norm_cfg),
    dict(type="Pad", size_divisor=32),
    dict(type="DefaultFormatBundle"),
    dict(type="Collect", keys=["img", "gt_bboxes", "gt_labels"]),
]
test_pipeline = [
    dict(type="LoadImageFromFile"),
    dict(
        type="MultiScaleFlipAug",
        img_scale=(896, 896),
        flip=False,
        transforms=[
            dict(type="Resize", keep_ratio=True),
            dict(type="RandomFlip"),
            dict(type="Normalize", **img_norm_cfg),
            dict(type="Pad", size_divisor=32),
            dict(type="ImageToTensor", keys=["img"]),
            dict(type="Collect", keys=["img"]),
        ],
    ),
]
common = dict(type="CocoDataset", classes=CLASSES, img_prefix="D:/NN/data/Train2000/visible/")
cfg.data.pop("samples_per_gpu", None)
cfg.data.pop("workers_per_gpu", None)
cfg.data.train = dict(
    **common,
    ann_file="D:/NN/work/splits-coco-goal/train.json",
    pipeline=train_pipeline,
    filter_empty_gt=False,
    test_mode=False,
)
cfg.data.val = dict(
    **common,
    ann_file="D:/NN/work/splits-coco-goal/val.json",
    pipeline=test_pipeline,
    test_mode=True,
)
cfg.data.test = dict(
    **common,
    ann_file="D:/NN/work/splits-coco-goal/val.json",
    pipeline=test_pipeline,
    test_mode=True,
)
cfg.data.train_dataloader = dict(samples_per_gpu=1, workers_per_gpu=0)
cfg.data.val_dataloader = dict(samples_per_gpu=1, workers_per_gpu=0)
cfg.data.test_dataloader = dict(samples_per_gpu=1, workers_per_gpu=0)

cfg.optimizer = dict(
    type="AdamW",
    lr=1e-4,
    weight_decay=0.05,
    paramwise_cfg=dict(
        custom_keys={
            "backbone": dict(lr_mult=0.1),
            "sampling_offsets": dict(lr_mult=0.1),
            "reference_points": dict(lr_mult=0.1),
        }
    ),
)
cfg.optimizer_config = dict(grad_clip=dict(max_norm=0.1, norm_type=2))
cfg.lr_config = dict(
    policy="step",
    step=[7],
    warmup="linear",
    warmup_iters=500,
    warmup_ratio=1e-3,
)
cfg.runner = dict(type="EpochBasedRunner", max_epochs=8)
cfg.checkpoint_config = dict(interval=1, max_keep_ckpts=9)
cfg.evaluation = dict(interval=1, metric="bbox", classwise=True, save_best="bbox_mAP")
cfg.log_config.interval = 50
cfg.fp16 = dict(loss_scale="dynamic")
cfg.load_from = (EXP / "coco-transfer-swint3x-12cls.pth").as_posix()
cfg.resume_from = None
cfg.work_dir = (EXP / "run").as_posix()
cfg.seed = 456
cfg.deterministic = False
cfg.cudnn_benchmark = False
cfg.mp_start_method = "spawn"
cfg.opencv_num_threads = 0
cfg.device = "cuda"
cfg.workflow = [("train", 1)]

EXP.mkdir(parents=True, exist_ok=True)
out = EXP / "config.py"
cfg.dump(str(out))
print(f"config={out}")
print(f"classes={len(CLASSES)} train=1757 val=400 batch=1 epochs=8")
print(f"backbone={cfg.model.backbone.type} checkpointing={cfg.model.backbone.use_checkpoint}")
print(f"load_from={cfg.load_from}")
