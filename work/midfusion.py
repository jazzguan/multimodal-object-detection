"""Mid-level fusion detector: RGB trunk + lightweight IR/depth branch gated at P3/P4.

Design (per Codex discussion, verified against our 7-channel baseline):
- visible (BGR, 3ch) goes through the full YOLO26 backbone, so COCO/our own pretrained
  weights are reused without a 7-channel stem hack;
- infrared (BGR, 3ch) + depth (1ch) go through a small encoder that stops at stride 16;
- at P3 (layer 4) and P4 (layer 6) the aux features are projected to the trunk width
  and added through a spatial gate initialised near 0.08, so training starts close to
  the RGB-only model and lets the aux path earn its weight;
- P5 and the neck/head stay untouched: one shared detection head.

The class subclasses ultralytics DetectionModel and overrides only `_predict_once`
(no forward hooks), so deepcopy in AMP checks and torch.save/load keep working.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from ultralytics.nn.modules.conv import Conv
from ultralytics.nn.tasks import DetectionModel


class AuxEncoder(nn.Module):
    """IR(3ch) + depth(1ch) -> P3 (stride 8, c3) and P4 (stride 16, c4) features."""

    def __init__(self, in_ch: int = 4, c2: int = 32, c3: int = 96, c4: int = 128):
        super().__init__()
        self.stem = nn.Sequential(
            Conv(in_ch, c2, 3, 2),          # /2
            Conv(c2, c2 * 2, 3, 2),         # /4
        )
        self.to_p3 = Conv(c2 * 2, c3, 3, 2)  # /8
        self.to_p4 = Conv(c3, c4, 3, 2)      # /16

    def forward(self, x: torch.Tensor):
        x = self.stem(x)
        f3 = self.to_p3(x)
        f4 = self.to_p4(f3)
        return f3, f4


class GatedFuse(nn.Module):
    """rgb + sigmoid(gate) * proj(aux), gate bias initialised so sigmoid ~= 0.08."""

    def __init__(self, c_rgb: int, c_aux: int, gate_bias: float = -2.4, proj_gamma: float = 0.1):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(c_aux, c_rgb, 1, bias=False),
            nn.BatchNorm2d(c_rgb),
        )
        nn.init.constant_(self.proj[1].weight, proj_gamma)
        self.gate = nn.Conv2d(c_rgb + c_aux, 1, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, gate_bias)

    def forward(self, rgb: torch.Tensor, aux: torch.Tensor) -> torch.Tensor:
        if aux.shape[-2:] != rgb.shape[-2:]:
            aux = nn.functional.interpolate(aux, size=rgb.shape[-2:], mode="nearest")
        a = self.proj(aux)
        g = torch.sigmoid(self.gate(torch.cat([rgb, aux], dim=1)))
        return rgb + g * a


class MidFusionDetectionModel(DetectionModel):
    """DetectionModel that consumes 7 channels but runs the trunk on RGB only."""

    def __init__(self, cfg: str = "yolo26m.yaml", nc: int = 12, ch: int = 7,
                 fuse_layers=(4, 6), aux_widths=(96, 128), modality_dropout: float = 0.1,
                 verbose: bool = False):
        super().__init__(cfg=cfg, ch=3, nc=nc, verbose=verbose)
        self.ch = ch                      # dataset feeds 7 channels
        self.yaml["channels"] = ch        # predictor reads channels from yaml
        self.fuse_layers = tuple(fuse_layers)
        self.modality_dropout = modality_dropout
        self.aux = AuxEncoder(in_ch=ch - 3, c3=aux_widths[0], c4=aux_widths[1])
        c3, c4 = self._probe_channels()
        self.fuse3 = GatedFuse(c3, aux_widths[0])
        self.fuse4 = GatedFuse(c4, aux_widths[1])

    @torch.no_grad()
    def _probe_channels(self, size: int = 128):
        self.eval()
        y = []
        x = torch.zeros(1, 3, size, size)
        for m in self.model:
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            x = m(x)
            y.append(x if m.i in self.save else None)
        return int(y[self.fuse_layers[0]].shape[1]), int(y[self.fuse_layers[1]].shape[1])

    def _predict_once(self, x, profile=False, visualize=False, embed=None):
        # During DetectionModel.__init__ the stride probe calls us with 3 channels
        # before aux/fuse modules exist; treat that as the RGB-only path.
        if x.shape[1] == 3:
            a3 = a4 = None
        else:
            if x.shape[1] != self.ch:
                raise ValueError(f"MidFusion expects {self.ch} input channels, got {x.shape[1]}")
            aux_in = x[:, 3:]
            if self.training and self.modality_dropout > 0:
                keep = (torch.rand(x.shape[0], 1, 1, 1, device=x.device) > self.modality_dropout).float()
                aux_in = aux_in * keep
            a3, a4 = self.aux(aux_in)
            x = x[:, :3]  # trunk only ever sees visible

        y = []
        for m in self.model:
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            x = m(x)
            if a3 is not None and m.i == self.fuse_layers[0]:
                x = self.fuse3(x, a3)
            elif a4 is not None and m.i == self.fuse_layers[1]:
                x = self.fuse4(x, a4)
            y.append(x if m.i in self.save else None)
        return x

    def gate_summary(self) -> str:
        vals = []
        for name, mod in (("P3", self.fuse3), ("P4", self.fuse4)):
            g = torch.sigmoid(mod.gate.bias).mean().item()
            vals.append(f"{name} gate~{g:.3f}")
        return ", ".join(vals)


def _intersect_init(model: MidFusionDetectionModel, sd: dict) -> tuple[int, int]:
    """Copy every matching tensor; the first conv accepts 3 of the 7 input channels."""
    own = model.state_dict()
    copied = skipped = 0
    for k, v in sd.items():
        if k not in own:
            skipped += 1
            continue
        if own[k].shape == v.shape:
            own[k].copy_(v.float())
            copied += 1
        elif k.endswith("model.0.conv.weight") and own[k].shape[1] == 3 <= v.shape[1]:
            own[k].copy_(v[:, :3].float())
            copied += 1
        else:
            skipped += 1
    model.load_state_dict(own)
    return copied, skipped


def build_midfusion(cfg: str = "yolo26m.yaml", nc: int = 12, init: str | Path | None = None,
                    verbose: bool = True) -> MidFusionDetectionModel:
    model = MidFusionDetectionModel(cfg=cfg, nc=nc, verbose=verbose)
    if init:
        ck = torch.load(str(init), map_location="cpu", weights_only=False)
        sd = ck["model"].state_dict() if isinstance(ck, dict) and "model" in ck else ck
        copied, skipped = _intersect_init(model, sd)
        print(f"[midfusion] init from {init}: copied {copied} tensors, skipped {skipped}", flush=True)
    n = sum(p.numel() for p in model.parameters())
    auxn = sum(p.numel() for p in model.aux.parameters()) + sum(p.numel() for p in model.fuse3.parameters()) + sum(p.numel() for p in model.fuse4.parameters())
    print(f"[midfusion] params {n/1e6:.2f}M total, aux+fuse {auxn/1e3:.1f}K, {model.gate_summary()}", flush=True)
    return model
