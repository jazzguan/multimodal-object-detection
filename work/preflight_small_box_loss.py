"""Preflight the small-box-weighted RT-DETR loss against the installed reference loss."""

from functools import partial
from pathlib import Path
import sys

import torch
from transformers import RTDetrImageProcessor, RTDetrV2Config, RTDetrV2ForObjectDetection

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work"))

from competition import NAMES
from rtdetr_trial import RGBTrain, SmallBoxRTDetrForObjectDetectionLoss, collate

WORK = ROOT / "work"
PRETRAINED = WORK / "external" / "rtdetr-v2-r18"
INIT = WORK / "rtdetr-v2-r18-640-goal-v1" / "best-at-epoch5.pt"


def build():
    config = RTDetrV2Config.from_pretrained(
        PRETRAINED, local_files_only=True, id2label=dict(enumerate(NAMES)),
        label2id={name: index for index, name in enumerate(NAMES)}, num_labels=len(NAMES),
    )
    model = RTDetrV2ForObjectDetection(config)
    state = torch.load(INIT, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"], strict=True)
    return model


def main():
    torch.set_num_threads(4)
    processor = RTDetrImageProcessor.from_pretrained(
        PRETRAINED, local_files_only=True, size={"height": 640, "width": 640},
    )
    dataset = RGBTrain(WORK / "splits-coco-goal" / "train.json")
    for index in range(min(200, len(dataset))):
        batch = collate([dataset[index]], processor)
        targets = [{name: target[name] for name in ("class_labels", "boxes")} for target in batch.labels]
        areas = targets[0]["boxes"][:, 2] * targets[0]["boxes"][:, 3]
        if (areas <= 0.0025).any():
            break
    else:
        raise AssertionError("No small target found in the first 200 training samples")
    print(f"preflight_sample_index={index} small_targets={(areas <= 0.0025).sum().item()} targets={len(areas)}")

    reference = build().train()
    equivalent = build().train()
    equivalent.loss_function = partial(SmallBoxRTDetrForObjectDetectionLoss, small_box_weight=1.0)
    torch.manual_seed(1234)
    expected = reference(pixel_values=batch.pixel_values, labels=targets)
    torch.manual_seed(1234)
    actual = equivalent(pixel_values=batch.pixel_values, labels=targets)
    delta = abs(expected.loss.item() - actual.loss.item())
    print(f"reference_loss={expected.loss.item():.9g} custom_weight1_loss={actual.loss.item():.9g} abs_delta={delta:.9g}")
    torch.testing.assert_close(actual.loss, expected.loss, rtol=0, atol=0)
    for key in expected.loss_dict:
        torch.testing.assert_close(actual.loss_dict[key], expected.loss_dict[key], rtol=0, atol=0)

    weighted = build().train()
    weighted.loss_function = partial(SmallBoxRTDetrForObjectDetectionLoss, small_box_weight=2.0)
    torch.manual_seed(1234)
    output = weighted(pixel_values=batch.pixel_values, labels=targets)
    assert torch.isfinite(output.loss)
    output.loss.backward()
    gradients = [parameter.grad for parameter in weighted.parameters() if parameter.grad is not None]
    assert gradients and all(torch.isfinite(gradient).all() for gradient in gradients)
    assert any(torch.count_nonzero(gradient) for gradient in gradients)
    print(f"custom_weight2_loss={output.loss.item():.9g} finite_backward=True gradient_tensors={len(gradients)}")
    print("small_box_loss_preflight=True")


if __name__ == "__main__":
    main()
