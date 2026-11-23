"""Prepare and smoke-test a zero-training DEIMv2 evaluation-resolution control."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--imgsz", type=int, default=1024)
    args = parser.parse_args()
    if args.imgsz < 128 or args.imgsz % 32:
        parser.error("imgsz must be a multiple of 32 and at least 128")
    if args.output_dir.exists():
        parser.error("output-dir must be new")
    args.base_config = args.base_config.resolve(strict=True)
    args.checkpoint = args.checkpoint.resolve(strict=True)
    args.upstream = args.upstream.resolve(strict=True)

    config = yaml.safe_load(args.base_config.read_text(encoding="utf-8"))
    assert config["val_dataloader"]["dataset"]["ann_file"].endswith("splits-coco-goal/val.json")
    assert config["epoches"] == 8
    original_size = list(config["eval_spatial_size"])
    for operation in config["val_dataloader"]["dataset"]["transforms"]["ops"]:
        if operation["type"] == "Resize":
            operation["size"] = [args.imgsz, args.imgsz]
    config["eval_spatial_size"] = [args.imgsz, args.imgsz]
    config["DEIMTransformer"]["eval_spatial_size"] = [args.imgsz, args.imgsz]
    config["output_dir"] = str(args.output_dir.resolve() / "run")
    assert config["train_dataloader"]["dataset"]["transforms"]["ops"][2]["size"] == original_size

    args.output_dir.mkdir(parents=True)
    config_path = args.output_dir / "config.yml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    original = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    assert original["last_epoch"] == 7
    removed = {}
    for scope, state in (("model", original["model"]), ("ema", original["ema"]["module"])):
        removed[scope] = {}
        for key in ("decoder.anchors", "decoder.valid_mask"):
            tensor = state.pop(key)
            removed[scope][key] = list(tensor.shape)
    checkpoint_path = args.output_dir / "checkpoint-eval.pth"
    torch.save(original, checkpoint_path)

    # Prove that only the two resolution caches changed; every learned tensor is identical.
    reference = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    transferred = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    for scope in ("model", "ema"):
        before = reference[scope] if scope == "model" else reference[scope]["module"]
        after = transferred[scope] if scope == "model" else transferred[scope]["module"]
        assert set(after) == set(before) - {"decoder.anchors", "decoder.valid_mask"}
        for key in after:
            assert torch.equal(before[key], after[key]), f"Changed tensor: {scope}.{key}"
    del reference, transferred, original

    from prepare_deimv2_trial import load_upstream
    load_upstream(args.upstream)
    sys.path.insert(0, str(args.upstream))
    from engine.core import YAMLConfig
    from PIL import Image
    from torchvision import transforms
    import ensemble

    yaml_config = YAMLConfig(str(config_path))
    model = yaml_config.model
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    result = model.load_state_dict(state["ema"]["module"], strict=False)
    assert set(result.missing_keys) == {"decoder.anchors", "decoder.valid_mask"}
    assert not result.unexpected_keys
    anchors = model.decoder.anchors
    valid_mask = model.decoder.valid_mask
    expected_positions = sum((args.imgsz // stride) ** 2 for stride in (8, 16, 32))
    assert anchors.shape == (1, expected_positions, 4)
    assert valid_mask.shape == (1, expected_positions, 1)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    processor = yaml_config.postprocessor.to(device).eval()
    resize = transforms.Compose([
        transforms.Resize([args.imgsz, args.imgsz]),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    image_path = ensemble.files("val")[0]
    with Image.open(image_path) as image:
        pixels = resize(image.convert("RGB")).unsqueeze(0).to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with torch.inference_mode():
        result = processor(model(pixels), torch.ones((1, 2), device=device))[0]
    assert torch.isfinite(result["scores"]).all()
    assert torch.isfinite(result["boxes"]).all()
    peak = torch.cuda.max_memory_allocated(device) // 2**20 if device.type == "cuda" else None

    # Upstream --test-only resumes strictly, so materialize the rebuilt, derived
    # caches in a separate checkpoint after the real forward has validated them.
    resume_state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    for state_dict in (resume_state["model"], resume_state["ema"]["module"]):
        state_dict["decoder.anchors"] = model.decoder.anchors.detach().cpu().clone()
        state_dict["decoder.valid_mask"] = model.decoder.valid_mask.detach().cpu().clone()
    resume_checkpoint_path = args.output_dir / "checkpoint-eval-resume.pth"
    torch.save(resume_state, resume_checkpoint_path)
    del resume_state

    summary = {
        "experiment": "deimv2-l-896-e8-eval1024-v1",
        "hypothesis": "A single 1024 evaluation of the locked 896 checkpoint may improve native localization without retraining or fusion tuning.",
        "base_config": str(args.base_config),
        "base_checkpoint": str(args.checkpoint),
        "base_checkpoint_sha256": sha256(args.checkpoint),
        "cache_less_preflight_checkpoint": str(checkpoint_path),
        "evaluation_checkpoint": str(resume_checkpoint_path),
        "evaluation_checkpoint_sha256": sha256(resume_checkpoint_path),
        "original_eval_size": original_size,
        "evaluation_size": [args.imgsz, args.imgsz],
        "validation_annotations": config["val_dataloader"]["dataset"]["ann_file"],
        "training_transforms_unchanged": True,
        "removed_resolution_caches": removed,
        "rebuilt_anchor_positions": expected_positions,
        "learned_tensors_identical": True,
        "preflight_image": image_path.stem,
        "preflight_scores_finite": True,
        "preflight_boxes_finite": True,
        "preflight_peak_allocated_mib": peak,
        "native_eval_completed": False,
        "ensemble_eval_performed": False,
        "submission_created": False,
    }
    (args.output_dir / "state.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
