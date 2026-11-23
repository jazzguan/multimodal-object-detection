"""Build a 7-channel RGBD-T yolo26l model from COCO pretrained weights.

The 3-channel stem is expanded by duplicating the RGB filters for the infrared
stem and averaging them for the single depth channel.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "baseline"))

import torch
import yaml
from ultralytics import YOLO

ARCH = ROOT / "work/rgbdt-yolo26s.yaml"
COCO = ROOT / "work/checkpoints/yolo26l-8.4.0.pt"
OUT = ROOT / "work/checkpoints/rgbdt-yolo26l-init7.pt"


def main():
    arch = yaml.safe_load(ARCH.read_text(encoding="utf-8"))
    arch["scale"] = "l"
    cfg = ROOT / "work/rgbdt-yolo26l.yaml"
    cfg.write_text(yaml.safe_dump(arch, sort_keys=False), encoding="utf-8")

    model = YOLO(str(cfg))
    model.load(str(COCO))
    coco = torch.load(COCO, map_location="cpu", weights_only=False)["model"]
    co = coco.state_dict()

    stem = model.model.model[0]
    rgb = co["model.0.conv.weight"]
    new = torch.nn.Conv2d(7, rgb.shape[0], 3, 2, 1, bias=False)
    with torch.no_grad():
        new.weight.copy_(torch.cat([rgb, rgb, rgb.mean(1, keepdim=True)], dim=1))
    stem.conv = new
    model.model.yaml["ch"] = 7

    torch.save({"model": model.model, "epoch": -1, "best_fitness": None,
                "optimizer": None, "train_args": {}}, OUT)
    total = sum(p.numel() for p in model.model.parameters()) / 1e6
    print(f"saved {OUT} params={total:.1f}M stem={model.model.model[0].conv}")


if __name__ == "__main__":
    main()
