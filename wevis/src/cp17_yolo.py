"""COCO YOLO11x transfer with parallel RGB and sensor convolutions at the stem."""
import os
from copy import deepcopy

from cp17_detector import ASSETS, ROOT, dimensions
import torch
from torch import nn
from torchvision.ops import batched_nms, box_convert

os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "runs" / "ultralytics"))
from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import DEFAULT_CFG
from ultralytics.utils.loss import v8DetectionLoss


class SensorStem(nn.Module):
    def __init__(self, stem):
        super().__init__()
        self.rgb = stem
        self.sensor = nn.Conv2d(3, stem.conv.out_channels, 3, stride=2, padding=1, bias=False)
        nn.init.zeros_(self.sensor.weight)
        self.f, self.i = stem.f, stem.i

    def forward(self, x):
        value = self.rgb.conv(x[:, :3])
        if x.shape[1] == 6:
            value = value + self.sensor(x[:, 3:])
        return self.rgb.act(self.rgb.bn(value))


class YoloDetector(nn.Module):
    def __init__(self, net, rgb_only):
        super().__init__()
        self.net = net
        self.rgb_only = rgb_only
        net.model[0] = SensorStem(net.model[0])
        self.sensor.requires_grad_(not rgb_only)

    @property
    def sensor(self):
        return self.net.model[0].sensor

    def forward(self, x, targets=None):
        return self.net(x[:, :3] if self.rgb_only else x)

    def rgb(self, x):
        return self.net(x)

    def decode_view(self, out, size, flipped, content=None):
        raw = out[0][0].float().T
        scores, ids = raw[:, 4:].flatten().topk(min(3000, raw[:, 4:].numel()))
        left, top, w, h = content or (0, 0, *dimensions(size))
        centers = raw[ids // (raw.shape[1]-4), :4]
        if flipped:
            left = dimensions(size)[0] - left - w
        centers = (centers - raw.new_tensor([left, top, 0, 0])) / raw.new_tensor([w, h, w, h])
        boxes = box_convert(centers, "cxcywh", "xyxy").clamp(0, 1)
        if flipped:
            boxes[:, [0, 2]] = 1-boxes[:, [2, 0]]
        labels = ids % (raw.shape[1]-4)
        valid = (boxes[:, 2:] > boxes[:, :2]).all(dim=1)
        boxes, scores, labels = boxes[valid], scores[valid], labels[valid]
        keep = batched_nms(boxes, scores, labels, .65)[:300]
        return boxes[keep], scores[keep], labels[keep]


def build(rgb_only, probe=None):
    coco = YOLO(str(ASSETS / "pretrained/yolo11x.pt")).model.float().eval()
    if probe is not None:
        with torch.no_grad():
            reference = coco(probe[:, :3])[0]
            stem = coco.model[0]
            coco.model[0] = SensorStem(stem)
            error = (coco(probe)[0]-reference).abs().max().item()
            coco.model[0] = stem
            if not error < 1e-6:
                raise ValueError(f"COCO RGB equivalence failed: {error}")
    net = DetectionModel(deepcopy(coco.yaml), ch=3, nc=12, verbose=False)
    net.load(coco)
    net.args = deepcopy(DEFAULT_CFG)
    model = YoloDetector(net, rgb_only)
    model.coco_probe_error = error if probe is not None else None
    return model, None


class YoloLoss:
    def __init__(self, model):
        self.loss = v8DetectionLoss(model.net)

    def __call__(self, outputs, targets, epoch):
        batch = dict(batch_idx=torch.cat([t["labels"].new_full((len(t["labels"]),), i)
                                          for i, t in enumerate(targets)]),
                     cls=torch.cat([t["labels"] for t in targets]).reshape(-1, 1),
                     bboxes=torch.cat([t["boxes"] for t in targets]))
        loss, _ = self.loss(outputs, batch)
        return {"total": loss.sum() / len(targets)}
