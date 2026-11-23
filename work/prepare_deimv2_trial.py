"""Prepare the full DINOv3-S/16 backbone transfer using official DEIMv2-L weights."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch
import yaml

from prepare_edgecrafter_trial import NAMES, TRAIN_ROOT, load_coco_transfer


def load_upstream(upstream):
    sys.path.insert(0, str(upstream))
    from engine.data.transforms._transforms import ConvertBoxes, ConvertPILImage
    from torchvision.transforms.v2 import Transform

    # The upstream transforms target TorchVision 0.20's private hook.
    if hasattr(Transform, "transform"):
        ConvertBoxes.transform = ConvertBoxes._transform
        ConvertPILImage.transform = ConvertPILImage._transform


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--pretrained", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=4)
    args = parser.parse_args()
    if args.epochs < 1 or args.output.exists():
        parser.error("Use a positive epoch count and a new output directory")

    torch.set_num_threads(2)
    torch.manual_seed(456)
    upstream = args.upstream.resolve(strict=True)
    pretrained = args.pretrained.resolve(strict=True)
    load_upstream(upstream)
    from engine.core import YAMLConfig
    from engine.core.yaml_utils import load_config

    template = upstream / "configs" / "deimv2" / "deimv2_dinov3_l_coco.yml"
    config = load_config(str(template), {})
    config.pop("__include__", None)
    hub = json.loads((pretrained / "config.json").read_text(encoding="utf-8"))
    for module, parameters in hub.items():
        config[module].update(parameters)
    config["DINOv3STAs"]["weights_path"] = None
    config["optimizer"]["lr"] = 0.00015
    config["ema"]["warmups"] = 150
    output = args.output.resolve()
    config.update(
        num_classes=len(NAMES), remap_mscoco_category=False, output_dir=str(output / "run"),
        epoches=args.epochs, flat_epoch=max(1, args.epochs // 2), no_aug_epoch=0,
        warmup_iter=150, print_freq=50, checkpoint_freq=1, sync_bn=False, use_ema=True,
    )
    for split in ("train", "val"):
        loader = config[f"{split}_dataloader"]
        loader.update(total_batch_size=2, num_workers=0)
        loader["dataset"].update(
            img_folder=(TRAIN_ROOT / "visible").resolve(strict=True).as_posix(),
            ann_file=(args.annotations / f"{split}.json").resolve(strict=True).as_posix(),
        )
    train = config["train_dataloader"]
    transforms = train["dataset"]["transforms"]
    keep = {"SanitizeBoundingBoxes", "RandomHorizontalFlip", "Resize", "ConvertPILImage", "Normalize", "ConvertBoxes"}
    transforms["ops"] = [item for item in transforms["ops"] if item["type"] in keep]
    transforms["policy"] = None
    train["collate_fn"].update(
        base_size_repeat=None, mixup_prob=0.0, mixup_epochs=[0, 0], copyblend_prob=0.0,
        copyblend_epochs=[0, 0], stop_epoch=args.epochs,
    )

    output.mkdir(parents=True)
    config_path = output / "config.yml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    cfg = YAMLConfig(str(config_path))
    model = cfg.model
    state, new_heads = load_coco_transfer(model, pretrained / "model.safetensors")
    torch.save({"model": state}, output / "coco-transfer.pth")
    model.eval()
    pixels, targets = next(iter(cfg.train_dataloader))
    with torch.inference_mode():
        prediction = model(pixels[:1])
    if prediction["pred_logits"].shape[-1] != len(NAMES) or not torch.isfinite(prediction["pred_boxes"]).all():
        raise ValueError("The validation forward pass failed")
    print(f"Loaded {len(state)} pretrained tensors, initialized {len(new_heads)} new head tensors")
    print(f"Validated RGB input {list(pixels.shape)}, labels={targets[0]['labels'].tolist()}")


if __name__ == "__main__":
    main()
