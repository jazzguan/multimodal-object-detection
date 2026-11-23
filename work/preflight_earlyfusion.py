"""Verify that zero-initialized 7-channel RT-DETRv2 is exactly the RGB model at initialization."""

from pathlib import Path
import sys

import torch
from PIL import Image
from transformers import RTDetrV2Config, RTDetrV2ForObjectDetection, RTDetrImageProcessor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "work"))

from competition import NAMES
from rtdetr_trial import EarlyFusionBackbone, auxiliary_pixels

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
    rgb = build().eval()
    early = build()
    early.model.backbone = EarlyFusionBackbone(early.model.backbone)
    early = early.eval()
    stem = early.model.backbone.rgb.model.embedder.embedder[0].convolution
    assert stem.weight.shape == (32, 7, 3, 3)
    assert torch.count_nonzero(stem.weight[:, 3:]) == 0
    processor = RTDetrImageProcessor.from_pretrained(
        PRETRAINED, local_files_only=True, size={"height": 640, "width": 640},
    )
    path = Path((WORK / "splits" / "val.txt").read_text(encoding="utf-8").splitlines()[0])
    with Image.open(path) as source:
        pixels = processor(source.convert("RGB"), return_tensors="pt").pixel_values
    auxiliary = auxiliary_pixels(path, processor.size).unsqueeze(0)
    with torch.inference_mode():
        expected = rgb(pixel_values=pixels)
        actual = early(pixel_values=torch.cat((pixels, auxiliary), dim=1))
    logit_delta = (expected.logits - actual.logits).abs().max().item()
    box_delta = (expected.pred_boxes - actual.pred_boxes).abs().max().item()
    print(f"image={path.name} logit_max_abs={logit_delta:.9g} box_max_abs={box_delta:.9g}")
    torch.testing.assert_close(actual.logits, expected.logits, rtol=0, atol=0)
    torch.testing.assert_close(actual.pred_boxes, expected.pred_boxes, rtol=0, atol=0)
    print("exact_initialization=True auxiliary_channels=4 stem_shape=(32,7,3,3)")


if __name__ == "__main__":
    main()
