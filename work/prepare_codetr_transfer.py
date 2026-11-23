from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import torch
from mmcv import Config

REPO = Path(r"D:\NN\work\external\Co-DETR")
EXP = Path(r"D:\NN\work\codetr-swint3x-896-e8-v1")
SOURCE = REPO / "models/co_deformable_detr_swin_tiny_3x_coco.pth"
OUT = EXP / "coco-transfer-swint3x-12cls.pth"
sys.path.insert(0, str(REPO))
from projects import *  # noqa: F401,F403,E402
from mmdet.models import build_detector  # noqa: E402

CLASSES = (
    "person", "boat", "animal", "seat", "sign", "bicycle",
    "car", "ball", "light", "garbage can", "uav", "tricycle",
)
# Source indices follow the standard COCO 80-class order. Multiple source rows
# are averaged only for a clear superclass or close visual/semantic relative.
COCO_SOURCES = {
    "person": [0],
    "boat": [8],
    "animal": [14, 15, 16, 17, 18, 19, 20, 21, 22, 23],
    "seat": [13, 56, 57],
    "sign": [11],
    "bicycle": [1],
    "car": [2],
    "ball": [32],
    "light": [9],
    "garbage can": [10, 12],
    "uav": [4, 33],
    "tricycle": [1, 3],
}
CLASS_KEYS = ("cls_branches", "fc_cls", "fc_reg", "conv_cls", "atss_cls")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def map_classifier_rows(source: torch.Tensor, target: torch.Tensor, key: str) -> torch.Tensor:
    if source.ndim < 1 or source.shape[1:] != target.shape[1:]:
        raise ValueError(f"Not a row-wise classifier transfer: {key} {source.shape} -> {target.shape}")
    if source.shape[0] == 80 and target.shape[0] == 12:
        rows = [source[COCO_SOURCES[name]].float().mean(dim=0) for name in CLASSES]
        return torch.stack(rows).to(dtype=target.dtype)
    if source.shape[0] == 81 and target.shape[0] == 13:
        rows = [source[COCO_SOURCES[name]].float().mean(dim=0) for name in CLASSES]
        rows.append(source[80].float())
        return torch.stack(rows).to(dtype=target.dtype)
    if source.shape[0] == 320 and target.shape[0] == 48:
        per_class = source.reshape(80, 4, *source.shape[1:])
        rows = [per_class[COCO_SOURCES[name]].float().mean(dim=0) for name in CLASSES]
        return torch.stack(rows).reshape_as(target).to(dtype=target.dtype)
    raise ValueError(f"Unexpected classifier shapes: {key} {source.shape} -> {target.shape}")


def main() -> None:
    if not SOURCE.exists():
        raise FileNotFoundError(SOURCE)
    cfg = Config.fromfile(str(EXP / "config.py"))
    torch.manual_seed(456)
    model = build_detector(cfg.model, train_cfg=cfg.get("train_cfg"), test_cfg=cfg.get("test_cfg"))
    model.init_weights()
    target_state = model.state_dict()

    checkpoint = torch.load(str(SOURCE), map_location="cpu")
    source_state = checkpoint.get("state_dict", checkpoint)
    source_state = {
        (key[7:] if key.startswith("module.") else key): value
        for key, value in source_state.items()
    }
    transferred = {}
    direct = []
    semantic = []
    for key, target_value in target_state.items():
        source_value = source_state.get(key)
        if source_value is not None and source_value.shape == target_value.shape:
            transferred[key] = source_value
            direct.append(key)
        elif (
            source_value is not None
            and any(token in key for token in CLASS_KEYS)
            and source_value.shape[0] in (80, 81, 320)
            and target_value.shape[0] in (12, 13, 48)
        ):
            transferred[key] = map_classifier_rows(source_value, target_value, key)
            semantic.append(key)
        else:
            source_shape = None if source_value is None else list(source_value.shape)
            raise RuntimeError(
                f"Unaccounted target tensor {key}: source={source_shape}, target={list(target_value.shape)}"
            )

    model.load_state_dict(transferred, strict=True)
    payload = {
        "meta": {
            "source": str(SOURCE),
            "source_sha256": sha256(SOURCE),
            "source_official_page": "https://github.com/Sense-X/Co-DETR",
            "CLASSES": CLASSES,
            "coco_sources": COCO_SOURCES,
            "seed_for_any_non_source_buffers": 456,
        },
        "state_dict": transferred,
    }
    torch.save(payload, str(OUT))
    report = {
        "source": str(SOURCE),
        "source_bytes": SOURCE.stat().st_size,
        "source_sha256": sha256(SOURCE),
        "output": str(OUT),
        "output_bytes": OUT.stat().st_size,
        "output_sha256": sha256(OUT),
        "target_tensor_count": len(target_state),
        "direct_tensor_count": len(direct),
        "semantic_classifier_tensor_count": len(semantic),
        "semantic_classifier_keys": semantic,
        "unaccounted_tensor_count": 0,
        "strict_load_verified": True,
        "coco_sources": COCO_SOURCES,
    }
    (EXP / "transfer-report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("semantic_classifier_keys", "coco_sources")}, indent=2))


if __name__ == "__main__":
    main()
