"""Run a real DEIMv2 forward/backward preflight at the configured resolution."""

import argparse
from pathlib import Path
import sys

import torch

from prepare_deimv2_trial import load_upstream


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    load_upstream(args.upstream.resolve(strict=True))
    sys.path.insert(0, str(args.upstream.resolve(strict=True)))
    from engine.core import YAMLConfig

    config = YAMLConfig(str(args.config.resolve(strict=True)))
    model = config.model
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    result = model.load_state_dict(state["model"], strict=False)
    print(f"transfer_missing={list(result.missing_keys)} transfer_unexpected={list(result.unexpected_keys)}", flush=True)
    device = torch.device("cuda:0")
    model = model.to(device)
    criterion = config.criterion.to(device)
    pixels, targets = next(iter(config.train_dataloader))
    pixels = pixels.to(device)
    targets = [{key: value.to(device) for key, value in target.items()} for target in targets]
    model.train()
    criterion.train()
    model.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.float16):
        outputs = model(pixels, targets)
        loss_dict = criterion(outputs, targets)
        loss = sum(loss_dict.values())
    assert torch.isfinite(loss), "Non-finite DEIMv2 loss"
    loss.backward()
    gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    assert gradients and all(torch.isfinite(gradient).all() for gradient in gradients)
    assert any(torch.count_nonzero(gradient) for gradient in gradients)
    peak = torch.cuda.max_memory_allocated(device) // 2**20
    print(f"preflight_shape={list(pixels.shape)} loss={loss.item():.6f} finite_backward=True "
          f"gradient_tensors={len(gradients)} peak_allocated_MiB={peak}", flush=True)


if __name__ == "__main__":
    main()
