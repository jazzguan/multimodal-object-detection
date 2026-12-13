"""Spatially gated RGB/infrared/depth detector. All coordinates are normalized."""

import math

import torch
from torch import nn
from torch.nn import functional as F


STRIDES = (4, 8, 16, 32)


def conv(in_channels, out_channels, kernel=3, stride=1):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel, stride, kernel // 2, bias=False),
        nn.GroupNorm(8, out_channels),
        nn.SiLU(inplace=True),
    )


class Residual(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.body = nn.Sequential(
            conv(channels, channels // 2, 1),
            conv(channels // 2, channels),
        )

    def forward(self, x):
        return x + self.body(x)


class SpatialFusion(nn.Module):
    """Learn a local reliability weight for each aligned sensor."""

    def __init__(self, channels):
        super().__init__()
        self.gate = nn.Sequential(conv(3 * channels, 16, 1), nn.Conv2d(16, 3, 3, padding=1))
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    def forward(self, features, available):
        logits = self.gate(torch.cat(features, dim=1))
        logits = logits.masked_fill(~available[:, :, None, None], -1e4)
        weights = logits.softmax(dim=1)
        return sum(value * weights[:, i:i + 1] for i, value in enumerate(features))


class Detector(nn.Module):
    """Four anchor-free prediction levels, each ordered dx, dy, log w/h, obj, classes."""

    def __init__(self, num_classes=12):
        super().__init__()
        self.stems = nn.ModuleList(
            nn.Sequential(conv(channels, 16, stride=2), conv(16, 32, stride=2), Residual(32))
            for channels in (3, 1, 1)
        )
        self.streams8 = nn.ModuleList(
            nn.Sequential(conv(32, 48, stride=2), Residual(48)) for _ in range(3)
        )
        self.fusion4 = SpatialFusion(32)
        self.fusion8 = SpatialFusion(48)
        self.stage16 = nn.Sequential(conv(48, 80, stride=2), Residual(80), Residual(80))
        self.stage32 = nn.Sequential(conv(80, 128, stride=2), Residual(128), Residual(128))
        self.lateral = nn.ModuleList(conv(channels, 48, 1) for channels in (32, 48, 80, 128))
        self.refine = nn.ModuleList(conv(48, 48) for _ in STRIDES)
        self.box_head = nn.Sequential(conv(48, 48), nn.Conv2d(48, 4, 1))
        self.score_head = nn.Sequential(conv(48, 48), nn.Conv2d(48, 1 + num_classes, 1))
        with torch.no_grad():
            nn.init.normal_(self.box_head[-1].weight, std=0.01)
            self.box_head[-1].bias[:2].zero_()
            self.box_head[-1].bias[2:].fill_(math.log(6))
            self.score_head[-1].bias[0] = math.log(0.01 / 0.99)

    def forward(self, images):
        if images.ndim != 4 or images.shape[1] != 5:
            raise ValueError("Expected B x 5 x H x W with RGB, infrared, depth in that order")
        if images.shape[-2] % 32 or images.shape[-1] % 32:
            raise ValueError("Both image dimensions must be multiples of 32")
        streams = torch.split(images, (3, 1, 1), dim=1)
        # A spatially flat channel carries no localization detail. The all-flat case
        # gives equal finite weights and still supports inference on empty frames.
        span = images.amax(dim=(-2, -1)) - images.amin(dim=(-2, -1))
        available = torch.stack((span[:, :3].amax(1), span[:, 3], span[:, 4]), dim=1) > 1e-6
        low = [stem(x) for stem, x in zip(self.stems, streams)]
        middle = [branch(x) for branch, x in zip(self.streams8, low)]
        p4 = self.fusion4(low, available)
        p8 = self.fusion8(middle, available)
        p16 = self.stage16(p8)
        p32 = self.stage32(p16)
        pyramid = [proj(x) for proj, x in zip(self.lateral, (p4, p8, p16, p32))]
        for i in (2, 1, 0):
            pyramid[i] = pyramid[i] + F.interpolate(pyramid[i + 1], scale_factor=2, mode="nearest")
        outputs = []
        for refine, level in zip(self.refine, pyramid):
            feature = refine(level)
            outputs.append(torch.cat((self.box_head(feature), self.score_head(feature)), dim=1))
        return outputs


def _assign(targets, shapes):
    """Reserve one nearby cell per instance before sharing the remaining center neighbors."""
    height, width = shapes[0]
    levels = [[] for _ in shapes]
    for batch_index, image_targets in enumerate(targets):
        objects = [[] for _ in shapes]
        for cls, cx, cy, w, h in image_targets.detach().cpu().tolist():
            size = math.sqrt(w * width * STRIDES[0] * h * height * STRIDES[0])
            level = min(len(shapes) - 1, max(0, math.floor(math.log2(max(size, 1) / 24) + 0.5)))
            rows, cols = shapes[level]
            x, y = cx * cols, cy * rows
            candidates = []
            for row in range(max(0, int(y) - 1), min(rows, int(y) + 2)):
                for col in range(max(0, int(x) - 1), min(cols, int(x) + 2)):
                    dx, dy = x - col - 0.5, y - row - 0.5
                    candidates.append((dx * dx + dy * dy, row, col))
            candidates.sort()
            objects[level].append((w * h, candidates, (int(cls), cx, cy, w, h)))
        for level, entries in enumerate(objects):
            entries.sort(key=lambda item: item[0])
            used = set()

            def claim(row, col, target):
                used.add((row, col))
                levels[level].append((batch_index, row, col, *target))

            for _, cells, target in entries:
                for _, row, col in cells:
                    if (row, col) not in used:
                        claim(row, col, target)
                        break
            neighbors = sorted((dist, i, row, col) for i, (_, cells, _) in enumerate(entries)
                               for dist, row, col in cells if dist <= 1.25)
            for _, i, row, col in neighbors:
                if (row, col) not in used:
                    claim(row, col, entries[i][2])
    return levels


def _box_corners(center, size):
    return torch.cat((center - size / 2, center + size / 2), dim=-1)


def _aligned_diou(center, size, target_center, target_size):
    box = _box_corners(center, size)
    target = _box_corners(target_center, target_size)
    intersection = (torch.minimum(box[:, 2:], target[:, 2:]) -
                    torch.maximum(box[:, :2], target[:, :2])).clamp_min(0).prod(dim=1)
    union = size.prod(dim=1) + target_size.prod(dim=1) - intersection
    enclosing = torch.maximum(box[:, 2:], target[:, 2:]) - torch.minimum(box[:, :2], target[:, :2])
    distance = (center - target_center).square().sum(dim=1)
    return intersection / union.clamp_min(1e-7) - distance / enclosing.square().sum(dim=1).clamp_min(1e-7)


def detection_loss(outputs, targets, *, quality_aware=True):
    """Robust objectness, class and box losses for normalized class/cx/cy/w/h labels."""
    assignments = _assign(targets, [level.shape[-2:] for level in outputs])
    total = outputs[0].new_zeros((), dtype=torch.float32)
    positives = 0
    for level, matches in zip(outputs, assignments):
        pred = level.float()
        obj = pred[:, 4]
        foreground = torch.zeros_like(obj, dtype=torch.bool)
        if matches:
            data = pred.new_tensor(matches)
            batch, row, col, cls = data[:, :4].long().unbind(1)
            foreground[batch, row, col] = True
            positive = pred[batch, :, row, col]
            obj_pos = positive[:, 4]

            # Blend cross entropy with bounded generalized cross entropy (q=0.7).
            # A contradictory class label has reduced influence while hard examples
            # still receive a nonzero cross-entropy gradient.
            log_pt = positive[:, 5:].log_softmax(1).gather(1, cls[:, None]).squeeze(1)
            generalized_ce = -torch.expm1(0.7 * log_pt) / 0.7
            total = total + (0.3 * (-log_pt) + 0.7 * generalized_ce).sum()

            scale = data.new_tensor((pred.shape[3], pred.shape[2]))
            cell = torch.stack((col, row), dim=1) + 0.5
            target_center = data[:, 4:6] * scale
            target_size = (data[:, 6:8] * scale).clamp_min(1e-6)
            center = cell + positive[:, :2]
            size = positive[:, 2:4].clamp(-7, 7).exp()
            diou = _aligned_diou(center, size, target_center, target_size)
            # Give tightly localized candidates higher scores before NMS. Keep a
            # foreground floor so initially inaccurate boxes can still be learned.
            if quality_aware:
                quality = 0.25 + 0.75 * diou.detach().clamp(0, 1)
                total = total + F.binary_cross_entropy_with_logits(obj_pos, quality, reduction="sum")
            else:
                total = total + ((1 - obj_pos.sigmoid()).square() * F.softplus(-obj_pos)).sum()
            regression = F.smooth_l1_loss(positive[:, :4], torch.cat(
                (target_center - cell, target_size.log()), dim=1), reduction="none").mean(1)
            total = total + (2 * (1 - diou) + regression).sum()
            positives += len(matches)
        # Bounded negative loss limits damage from unlabeled foreground regions.
        log_p_bg = F.logsigmoid(-obj)
        neg_loss = obj.sigmoid().square() * (-torch.expm1(0.5 * log_p_bg) / 0.5)
        total = total + neg_loss.masked_fill(foreground, 0).sum()
    return total / max(positives, len(targets), 1)


def _class_nms(boxes, labels, iou_threshold, limit):
    """Boxes enter sorted by score. CPU suppression avoids per-box GPU synchronization."""
    boxes = boxes.detach().cpu()
    labels = labels.detach().cpu()
    areas = (boxes[:, 2:] - boxes[:, :2]).prod(1)
    remaining = torch.arange(len(boxes))
    keep = []
    while remaining.numel() and len(keep) < limit:
        i = remaining[0].item()
        keep.append(i)
        rest = remaining[1:]
        wh = (torch.minimum(boxes[i, 2:], boxes[rest, 2:]) -
              torch.maximum(boxes[i, :2], boxes[rest, :2])).clamp_min_(0)
        overlap = wh.prod(1)
        iou = overlap / (areas[i] + areas[rest] - overlap).clamp_min(1e-12)
        remaining = rest[(labels[rest] != labels[i]) | (iou <= iou_threshold)]
    return keep


def fuse_flipped_heads(original, mirrored):
    """Combine original and horizontal-flip predictions on the four feature grids before NMS."""
    merged = []
    for direct, flipped in zip(original, mirrored, strict=True):
        a = direct.float()
        b = flipped.float().flip(-1)
        pa, pb = a[:, 4:5].sigmoid(), b[:, 4:5].sigmoid()
        fraction_b = pb / (pa + pb).clamp_min(1e-10)
        # The center is cell + 0.5 + offset. Reflecting a cell reverses dx.
        aligned_offsets = b[:, :2].clone()
        aligned_offsets[:, 0].neg_()
        center = torch.lerp(a[:, :2], aligned_offsets, fraction_b)
        wh_a, wh_b = a[:, 2:4].clamp(-7, 7).exp(), b[:, 2:4].clamp(-7, 7).exp()
        log_size = torch.lerp(wh_a, wh_b, fraction_b).log()
        obj = torch.logit((pa + pb) / 2, eps=1e-7)
        # The resulting objectness times class probability equals the mean joint score.
        cls = torch.lerp(a[:, 5:].softmax(1), b[:, 5:].softmax(1), fraction_b)
        merged.append(torch.cat((center, log_size, obj, cls.clamp_min(1e-10).log()), dim=1))
    return merged


@torch.no_grad()
def decode_predictions(outputs, conf_threshold=0.05, iou_threshold=0.5, max_detections=100):
    """Return clipped class/cx/cy/w/h/confidence rows, sorted by descending confidence."""
    if not (0 <= conf_threshold <= 1 and 0 <= iou_threshold <= 1 and 0 <= max_detections <= 100):
        raise ValueError("Thresholds must be in [0, 1] and max_detections must be in [0, 100]")
    all_scores, all_classes, all_boxes = [], [], []
    for level in outputs:
        pred = level.float().permute(0, 2, 3, 1)
        _, height, width, _ = pred.shape
        cls_prob, cls = pred[..., 5:].softmax(-1).max(-1)
        scores = cls_prob * pred[..., 4].sigmoid()
        y, x = torch.meshgrid(torch.arange(height, device=pred.device),
                              torch.arange(width, device=pred.device), indexing="ij")
        scale = pred.new_tensor((width, height))
        center = (torch.stack((x, y), dim=-1) + 0.5 + pred[..., :2]) / scale
        size = pred[..., 2:4].clamp(-7, 7).exp() / scale
        boxes = _box_corners(center, size).clamp(0, 1)
        valid = (boxes[..., 2:] > boxes[..., :2]).all(-1) & torch.isfinite(scores)
        all_scores.append(scores.masked_fill(~valid, -1).flatten(1))
        all_classes.append(cls.flatten(1))
        all_boxes.append(boxes.flatten(1, 2))

    results = []
    for scores, labels, boxes in zip(torch.cat(all_scores, 1), torch.cat(all_classes, 1),
                                     torch.cat(all_boxes, 1)):
        scores, indices = scores.topk(min(1000, scores.numel()))
        valid = scores >= conf_threshold
        scores, indices = scores[valid], indices[valid]
        boxes, labels = boxes[indices], labels[indices]
        keep = _class_nms(boxes, labels, iou_threshold, max_detections)
        boxes = boxes[keep]
        center = (boxes[:, :2] + boxes[:, 2:]) / 2
        size = boxes[:, 2:] - boxes[:, :2]
        results.append(torch.cat((labels[keep, None].float(), center, size, scores[keep, None]), dim=1))
    return results
