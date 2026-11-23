from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
from mmcv import Config
from mmcv.parallel import MMDataParallel, scatter_kwargs
from mmcv.runner import load_checkpoint, wrap_fp16_model

REPO = Path(r"D:\NN\work\external\Co-DETR")
EXP = Path(r"D:\NN\work\codetr-swint3x-896-e8-v1")
sys.path.insert(0, str(REPO))
from projects import *  # noqa: F401,F403,E402
from mmdet.datasets import build_dataloader, build_dataset  # noqa: E402
from mmdet.models import build_detector  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def main() -> None:
    parser = argparse.ArgumentParser(description="Check one training and one validation image")
    parser.add_argument("--config", type=Path, default=EXP / "config.py")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    use_cuda = args.device == "cuda"
    torch.manual_seed(456)
    if use_cuda:
        torch.cuda.manual_seed_all(456)
    else:
        torch.set_num_threads(3)
    cfg = Config.fromfile(str(args.config))
    train_set = build_dataset(cfg.data.train)
    val_set = build_dataset(cfg.data.val)
    train_loader = build_dataloader(train_set, samples_per_gpu=1, workers_per_gpu=0, dist=False, shuffle=True, seed=456)
    val_loader = build_dataloader(val_set, samples_per_gpu=1, workers_per_gpu=0, dist=False, shuffle=False)
    train_batch = next(iter(train_loader))
    val_batch = next(iter(val_loader))
    input_shape = list(train_batch["img"].data[0].shape)
    train_labels = torch.cat([x for x in train_batch["gt_labels"].data[0]])
    assert int(train_labels.min()) >= 0 and int(train_labels.max()) < len(train_set.CLASSES)
    assert val_set.CLASSES == train_set.CLASSES

    model = build_detector(cfg.model, train_cfg=cfg.get("train_cfg"), test_cfg=cfg.get("test_cfg"))
    model.init_weights()
    checkpoint_path = Path(cfg.load_from)
    load_checkpoint(model, str(checkpoint_path), map_location="cpu", strict=True)
    if use_cuda:
        wrap_fp16_model(model)
        model = MMDataParallel(model.cuda(), device_ids=[0])
        torch.cuda.reset_peak_memory_stats()
    else:
        train_batch = scatter_kwargs((), train_batch, [-1])[1][0]
        val_batch = scatter_kwargs((), val_batch, [-1])[1][0]

    model.train()
    train_output = model.train_step(train_batch, None)
    loss = train_output["loss"]
    train_log_vars = {k: float(v) for k, v in train_output["log_vars"].items()}
    print("train_log_vars=" + json.dumps(train_log_vars), flush=True)
    assert torch.isfinite(loss), (loss, train_log_vars)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    finite = all(bool(torch.isfinite(grad).all()) for grad in grads)
    assert grads and finite
    train_peak = int(torch.cuda.max_memory_allocated() / 1024**2) if use_cuda else None

    model.eval()
    with torch.no_grad():
        val_output = model(return_loss=False, rescale=True, **val_batch)
    assert len(val_output) == 1
    assert len(val_output[0]) == len(val_set.CLASSES)
    val_box_count = sum(int(x.shape[0]) for x in val_output[0])
    eval_peak = int(torch.cuda.max_memory_allocated() / 1024**2) if use_cuda else None

    report = {
        "status": "passed",
        "config": str(args.config),
        "config_sha256": sha256(args.config),
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256(checkpoint_path),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if use_cuda else None,
        "input_shape": input_shape,
        "train_images": len(train_set),
        "val_images": len(val_set),
        "classes": list(train_set.CLASSES),
        "cat2label": train_set.cat2label,
        "loss": float(loss.detach().cpu()),
        "gradient_tensor_count": len(grads),
        "all_gradients_finite": finite,
        "train_log_vars": train_log_vars,
        "val_result_images": len(val_output),
        "val_result_classes": len(val_output[0]),
        "val_box_count_first_image": val_box_count,
        "train_peak_allocated_mib": train_peak,
        "peak_allocated_mib": eval_peak,
    }
    output = "preflight.json" if use_cuda else "preflight-cpu.json"
    (args.config.parent / output).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "train_log_vars"}, indent=2))


if __name__ == "__main__":
    main()
