"""Prepare and check an EdgeCrafter-S transfer run using official COCO weights."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch
import yaml
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from competition import NAMES, TRAIN_ROOT


def load_coco_transfer(model, weights):
    state = load_file(weights, device="cpu")
    target_state = model.state_dict()
    compatible = {key: value for key, value in state.items()
                  if key in target_state and value.shape == target_state[key].shape}
    missing = model.load_state_dict(compatible, strict=False).missing_keys
    fixed_decoder_constants = {"decoder.up", "decoder.reg_scale"}
    missing_heads = set(missing) - fixed_decoder_constants
    if any(not (key.startswith("decoder.") and ("score_head" in key or "denoising_class_embed" in key))
           for key in missing_heads):
        raise ValueError(f"Unexpected missing pretrained tensors: {missing_heads}")
    return compatible, missing_heads


def trial_config(base, annotations, output, epochs):
    from engine.core.yaml_utils import load_config

    config = load_config(str(base), {})
    config.pop("__include__", None)
    config.update(num_classes=len(NAMES), remap_mscoco_category=False, output_dir=str(output / "run"),
                  epochs=epochs, flat_epoch=epochs // 2, warmup_iter=200, print_freq=50,
                  checkpoint_freq=1, sync_bn=False)
    config["ViTAdapter"]["skip_load_backbone"] = True
    config["optimizer"]["lr"] = 0.00015
    config["ema"]["warmups"] = 150
    for split, name in (("train", "train_dataloader"), ("val", "val_dataloader")):
        loader = config[name]
        loader.update(total_batch_size=2, num_workers=0)
        loader["dataset"].update(img_folder=(TRAIN_ROOT / "visible").resolve(strict=True).as_posix(),
                                 ann_file=(annotations / f"{split}.json").resolve(strict=True).as_posix())
    train = config["train_dataloader"]
    transforms = train["dataset"]["transforms"]
    keep = {"SanitizeBoundingBoxes", "RandomHorizontalFlip", "Resize", "ConvertPILImage", "Normalize", "ConvertBoxes"}
    transforms["ops"] = [item for item in transforms["ops"] if item["type"] in keep]
    transforms.update(policy="default", mosaic_prob=0.0, mosaic_epoch=0, stop_epoch=epochs)
    train["collate_fn"].update(mixup_prob=0.0, mixup_epoch=0)
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args()

    torch.set_num_threads(2)
    torch.manual_seed(456)
    upstream = args.upstream.resolve(strict=True)
    sys.path.insert(0, str(upstream))
    from engine.core import YAMLConfig

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    config = trial_config(upstream / "configs" / "ecdet" / "ecdet_s.yml", args.annotations, output, args.epochs)
    config_path = output / "config.yml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    cfg = YAMLConfig(str(config_path))
    model = cfg.model
    compatible, missing_heads = load_coco_transfer(model, args.weights)
    weights = output / "coco-transfer.pth"
    # Save the compatible state only, allowing the new twelve-class head to initialize normally.
    torch.save({"model": compatible}, weights)
    model.eval()
    pixels, targets = next(iter(cfg.val_dataloader))
    with torch.inference_mode():
        prediction = model(pixels[:1])
    if prediction["pred_logits"].shape[-1] != len(NAMES) or not torch.isfinite(prediction["pred_boxes"]).all():
        raise ValueError("The validation forward pass failed")
    print(f"Loaded {len(compatible)} pretrained tensors; initialized {len(missing_heads)} new head tensors")
    print(f"Validated RGB input {list(pixels.shape)}, sample labels={targets[0]['labels'].tolist()}")
    print(config_path, weights)


if __name__ == "__main__":
    main()
