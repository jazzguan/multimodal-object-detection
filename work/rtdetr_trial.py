"""Train or evaluate RT-DETRv2 on the fixed Train2000 holdout."""

from __future__ import annotations

import argparse
from collections import defaultdict
import copy
import json
from pathlib import Path
import random
import sys
from functools import partial
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import cv2
from PIL import Image, ImageOps
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import (
    RTDetrImageProcessor,
    RTDetrV2Config,
    RTDetrV2ForObjectDetection,
)
from transformers.models.rt_detr_v2.modeling_rt_detr_v2 import RTDetrV2Decoder, RTDetrV2HybridEncoder
from transformers.image_transforms import center_to_corners_format
from transformers.loss.loss_for_object_detection import generalized_box_iou
from transformers.loss.loss_rt_detr import RTDetrLoss, _set_aux_loss

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ensemble
from competition import NAMES, TRAIN_ROOT, WORK
from goal_candidate import SLOT_MODES, evaluate_slot_replacements, small_box_coverage
from ultralytics.data.multimodal import read_three_modal_image


class SmallBoxRTDetrLoss(RTDetrLoss):
    """RT-DETR loss with normalized relative weighting for small-target localization."""

    def __init__(self, config, small_box_weight):
        super().__init__(config)
        self.small_box_weight = float(small_box_weight)

    def loss_boxes(self, outputs, targets, indices, num_boxes):
        if "pred_boxes" not in outputs:
            raise KeyError("No predicted boxes found in outputs")
        idx = self._get_source_permutation_idx(indices)
        src_boxes = outputs["pred_boxes"][idx]
        target_boxes = torch.cat([target["boxes"][i] for target, (_, i) in zip(targets, indices)], dim=0)
        areas = target_boxes[:, 2] * target_boxes[:, 3]
        weights = torch.where(areas <= 0.0025, self.small_box_weight, 1.0)
        if weights.numel():
            weights = weights / weights.mean()
        loss_bbox = F.l1_loss(src_boxes, target_boxes, reduction="none")
        loss_giou = 1 - torch.diag(
            generalized_box_iou(center_to_corners_format(src_boxes), center_to_corners_format(target_boxes))
        )
        return {
            "loss_bbox": (loss_bbox * weights[:, None]).sum() / num_boxes,
            "loss_giou": (loss_giou * weights).sum() / num_boxes,
        }


def SmallBoxRTDetrForObjectDetectionLoss(
    logits, labels, device, pred_boxes, config, outputs_class=None, outputs_coord=None,
    enc_topk_logits=None, enc_topk_bboxes=None, denoising_meta_values=None, small_box_weight=2.0, **kwargs,
):
    criterion = SmallBoxRTDetrLoss(config, small_box_weight).to(device)
    outputs_loss = {"logits": logits, "pred_boxes": pred_boxes}
    auxiliary_outputs = None
    if config.auxiliary_loss:
        if denoising_meta_values is not None:
            dn_out_coord, outputs_coord = torch.split(outputs_coord, denoising_meta_values["dn_num_split"], dim=2)
            dn_out_class, outputs_class = torch.split(outputs_class, denoising_meta_values["dn_num_split"], dim=2)
        auxiliary_outputs = _set_aux_loss(outputs_class[:, :-1].transpose(0, 1), outputs_coord[:, :-1].transpose(0, 1))
        outputs_loss["auxiliary_outputs"] = auxiliary_outputs
        outputs_loss["auxiliary_outputs"].extend(_set_aux_loss([enc_topk_logits], [enc_topk_bboxes]))
        if denoising_meta_values is not None:
            outputs_loss["dn_auxiliary_outputs"] = _set_aux_loss(
                dn_out_class.transpose(0, 1), dn_out_coord.transpose(0, 1)
            )
            outputs_loss["denoising_meta_values"] = denoising_meta_values
    loss_dict = criterion(outputs_loss, labels)
    return sum(loss_dict.values()), loss_dict, auxiliary_outputs


class MultimodalBackbone(nn.Module):
    """Inject IR and depth features into the stride-8 and stride-16 RGB features."""

    def __init__(self, rgb):
        super().__init__()
        from midfusion import AuxEncoder, GatedFuse

        self.rgb = rgb
        channels = rgb.intermediate_channel_sizes
        self.aux = AuxEncoder(c2=16, c3=48, c4=64)
        self.fuse = nn.ModuleList([GatedFuse(channels[0], 48, proj_gamma=0.0),
                                  GatedFuse(channels[1], 64, proj_gamma=0.0)])

    def forward(self, pixel_values, pixel_mask):
        features = self.rgb(pixel_values[:, :3], pixel_mask)
        if pixel_values.shape[1] == 3:
            return features

        aux = self.aux(pixel_values[:, 3:])
        keep = None
        if self.training:
            keep = torch.rand(pixel_values.shape[0], 1, 1, 1, device=pixel_values.device) >= 0.1
        for index, (fuse, auxiliary) in enumerate(zip(self.fuse, aux)):
            rgb, mask = features[index]
            fused = fuse(rgb, auxiliary)
            if keep is not None:
                fused = torch.where(keep, fused, rgb)
            features[index] = (fused, mask)
        return features


class EarlyFusionBackbone(nn.Module):
    """Expand the RGB stem to seven channels with exact zero-initialized auxiliary weights."""

    def __init__(self, rgb):
        super().__init__()
        self.rgb = rgb
        self.intermediate_channel_sizes = rgb.intermediate_channel_sizes
        stem = rgb.model.embedder.embedder[0].convolution
        expanded = nn.Conv2d(
            7, stem.out_channels, kernel_size=stem.kernel_size, stride=stem.stride,
            padding=stem.padding, dilation=stem.dilation, groups=1, bias=stem.bias is not None,
        )
        expanded.to(device=stem.weight.device, dtype=stem.weight.dtype)
        with torch.no_grad():
            expanded.weight.zero_()
            expanded.weight[:, :3].copy_(stem.weight)
            if stem.bias is not None:
                expanded.bias.copy_(stem.bias)
        rgb.model.embedder.embedder[0].convolution = expanded
        rgb.model.embedder.num_channels = 7

    def forward(self, pixel_values, pixel_mask):
        return self.rgb(pixel_values, pixel_mask)


class RGBDetailBackbone(nn.Module):
    """Retain stride-4 RGB detail in the existing stride-8 prediction path."""

    def __init__(self, rgb):
        super().__init__()
        self.rgb = rgb
        stride4_channels = rgb.model.config.hidden_sizes[0]
        stride8_channels = rgb.intermediate_channel_sizes[0]
        self.detail = nn.Sequential(
            nn.PixelUnshuffle(2),
            nn.Conv2d(4 * stride4_channels, stride8_channels, 1, bias=False),
            nn.BatchNorm2d(stride8_channels),
        )
        nn.init.zeros_(self.detail[-1].weight)

    def forward(self, pixel_values, pixel_mask):
        rgb = self.rgb.model(pixel_values, output_hidden_states=True)
        stride8, *deeper = rgb.feature_maps
        stride8 = stride8 + self.detail(rgb.hidden_states[1])
        return [
            (feature, nn.functional.interpolate(pixel_mask[None].float(), size=feature.shape[-2:]).bool()[0])
            for feature in (stride8, *deeper)
        ]


class Stride4TriBackbone(nn.Module):
    """Expose stride-4/8/16 RGB features; the stride-32 level is dropped."""

    def __init__(self, rgb):
        super().__init__()
        self.rgb = rgb

    def forward(self, pixel_values, pixel_mask):
        outputs = self.rgb.model(pixel_values, output_hidden_states=True)
        detail = outputs.hidden_states[1]
        stride8, stride16, _ = outputs.feature_maps
        return [
            (feature, nn.functional.interpolate(pixel_mask[None].float(), size=feature.shape[-2:]).bool()[0])
            for feature in (detail, stride8, stride16)
        ]


def build_stride4_tri(pretrained: Path, id2label: dict, label2id: dict):
    """Load the 3-level COCO checkpoint, then rewire the pyramid to strides 4/8/16."""
    model = RTDetrV2ForObjectDetection.from_pretrained(
        pretrained, local_files_only=True, ignore_mismatched_sizes=True,
        id2label=id2label, label2id=label2id, num_labels=len(NAMES),
    )
    model.model.backbone = Stride4TriBackbone(model.model.backbone)

    def projection(in_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, model.config.encoder_hidden_dim, 1, bias=False),
            nn.BatchNorm2d(model.config.encoder_hidden_dim),
        )

    old_projs = list(model.model.encoder_input_proj)
    stride4_proj = projection(64)
    with torch.no_grad():
        stride4_proj[0].weight.copy_(old_projs[0][0].weight[:, :64])
        stride4_proj[1].load_state_dict(old_projs[0][1].state_dict())
    model.model.encoder_input_proj[0] = stride4_proj
    model.model.encoder_input_proj[1] = old_projs[0]
    model.model.encoder_input_proj[2] = old_projs[1]
    model.config.encoder_in_channels = [64, 128, 256]
    model.config.decoder_in_channels = [256, 256, 256]
    model.config.feat_strides = [4, 8, 16]
    model.model.encoder.in_channels = [64, 128, 256]
    model.model.encoder.out_channels = [256, 256, 256]
    model.model.encoder.feat_strides = [4, 8, 16]
    model.model.encoder.out_strides = [4, 8, 16]
    return model


class Stride4QuadBackbone(nn.Module):
    """Expose stride-4/8/16/32 RGB features, keeping the original large-object path."""

    def __init__(self, rgb):
        super().__init__()
        self.rgb = rgb

    def forward(self, pixel_values, pixel_mask):
        outputs = self.rgb.model(pixel_values, output_hidden_states=True)
        detail = outputs.hidden_states[1]
        stride8, stride16, stride32 = outputs.feature_maps
        return [
            (feature, nn.functional.interpolate(pixel_mask[None].float(), size=feature.shape[-2:]).bool()[0])
            for feature in (detail, stride8, stride16, stride32)
        ]


def _copy_decoder_weights(old, new, config):
    """Copy decoder weights and expand deformable attention from 3 to 4 levels."""
    new_state = new.state_dict()
    for key, value in old.state_dict().items():
        if "encoder_attn.sampling_offsets" in key or "encoder_attn.attention_weights" in key:
            continue
        if key in new_state and new_state[key].shape == value.shape:
            new_state[key] = value
    new.load_state_dict(new_state)
    heads = config.decoder_attention_heads
    points = config.decoder_n_points
    dim = config.d_model
    for index, (old_layer, new_layer) in enumerate(zip(old.layers, new.layers)):
        for name, tail in (("sampling_offsets", 2), ("attention_weights", 1)):
            old_module = getattr(old_layer.encoder_attn, name)
            new_module = getattr(new_layer.encoder_attn, name)
            with torch.no_grad():
                old_weight = old_module.weight.view(heads, 3, points, tail, dim)
                new_weight = new_module.weight.view(heads, 4, points, tail, dim)
                new_weight.zero_()
                new_weight[:, :3].copy_(old_weight)
                old_bias = old_module.bias.view(heads, 3, points, tail)
                new_bias = new_module.bias.view(heads, 4, points, tail)
                new_bias.zero_()
                new_bias[:, :3].copy_(old_bias)


def build_stride4_quad(pretrained: Path, id2label: dict, label2id: dict):
    """Keep strides 8/16/32 and add a trainable stride-4 level to encoder and decoder."""
    model = RTDetrV2ForObjectDetection.from_pretrained(
        pretrained, local_files_only=True, ignore_mismatched_sizes=True,
        id2label=id2label, label2id=label2id, num_labels=len(NAMES),
    )
    config4 = copy.deepcopy(model.config)
    config4.encoder_in_channels = [64, 128, 256, 512]
    config4.decoder_in_channels = [256, 256, 256, 256]
    config4.feat_strides = [4, 8, 16, 32]
    config4.num_feature_levels = 4
    config4.decoder_n_levels = 4

    old_model = model.model
    old_projs = list(old_model.encoder_input_proj)
    stride4_proj = nn.Sequential(
        nn.Conv2d(64, config4.encoder_hidden_dim, 1, bias=False),
        nn.BatchNorm2d(config4.encoder_hidden_dim),
    )
    with torch.no_grad():
        stride4_proj[0].weight.copy_(old_projs[0][0].weight[:, :64])
        stride4_proj[1].load_state_dict(old_projs[0][1].state_dict())
    old_model.encoder_input_proj = nn.ModuleList([stride4_proj, old_projs[0], old_projs[1], old_projs[2]])
    old_model.backbone = Stride4QuadBackbone(old_model.backbone)

    old_encoder = old_model.encoder
    new_encoder = RTDetrV2HybridEncoder(config4)
    new_encoder.encoder.load_state_dict(old_encoder.encoder.state_dict())
    for index in range(2):
        new_encoder.lateral_convs[index].load_state_dict(old_encoder.lateral_convs[index].state_dict())
        new_encoder.fpn_blocks[index].load_state_dict(old_encoder.fpn_blocks[index].state_dict())
    for new_index, old_index in ((1, 0), (2, 1)):
        new_encoder.downsample_convs[new_index].load_state_dict(old_encoder.downsample_convs[old_index].state_dict())
        new_encoder.pan_blocks[new_index].load_state_dict(old_encoder.pan_blocks[old_index].state_dict())
    old_model.encoder = new_encoder

    old_decoder = old_model.decoder
    new_decoder = RTDetrV2Decoder(config4)
    _copy_decoder_weights(old_decoder, new_decoder, config4)
    new_decoder.class_embed = model.class_embed
    new_decoder.bbox_embed = model.bbox_embed
    old_model.decoder = new_decoder

    extra_decoder_proj = nn.Sequential(
        nn.Conv2d(256, config4.d_model, 1, bias=False),
        nn.BatchNorm2d(config4.d_model, config4.batch_norm_eps),
    )
    extra_decoder_proj.load_state_dict(old_model.decoder_input_proj[2].state_dict())
    old_model.decoder_input_proj.append(extra_decoder_proj)

    for target in (model.config, old_model.config):
        target.encoder_in_channels = config4.encoder_in_channels
        target.decoder_in_channels = config4.decoder_in_channels
        target.feat_strides = config4.feat_strides
        target.num_feature_levels = 4
        target.decoder_n_levels = 4
    return model


def auxiliary_pixels(path, size, flip=False):
    paired = read_three_modal_image(path)[..., 3:]
    if flip:
        paired = paired[:, ::-1]
    size_wh = (size["width"], size["height"])
    infrared = cv2.resize(paired[..., :3], size_wh, interpolation=cv2.INTER_LINEAR)
    depth = cv2.resize(paired[..., 3], size_wh, interpolation=cv2.INTER_NEAREST)
    pixels = np.concatenate((infrared, depth[..., None]), axis=-1)
    return torch.from_numpy(pixels).permute(2, 0, 1).float().div_(255)


class RGBTrain(Dataset):
    def __init__(self, annotation_file, auxiliary_size=None):
        coco = json.loads(annotation_file.read_text(encoding="utf-8"))
        self.images = coco["images"]
        self.annotations = defaultdict(list)
        self.auxiliary_size = auxiliary_size
        for annotation in coco["annotations"]:
            self.annotations[annotation["image_id"]].append(annotation)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        record = self.images[index]
        image_id = record["id"]
        path = TRAIN_ROOT / "visible" / record["file_name"]
        with Image.open(path) as source:
            image = source.convert("RGB")
        boxes = self.annotations[image_id]
        flip = random.random() < 0.5
        if flip:
            image = ImageOps.mirror(image)
            flipped = []
            for box in boxes:
                x, y, width, height = box["bbox"]
                flipped.append({**box, "bbox": [image.width - x - width, y, width, height]})
            boxes = flipped
        auxiliary = auxiliary_pixels(path, self.auxiliary_size, flip) if self.auxiliary_size else None
        return image, {"image_id": image_id, "annotations": boxes}, auxiliary


def load_coco_validation(annotation_file: Path):
    """Build normalized xyxy ground truth and image paths from one COCO file."""
    coco = json.loads(annotation_file.read_text(encoding="utf-8"))
    by_image = defaultdict(list)
    for annotation in coco["annotations"]:
        by_image[annotation["image_id"]].append(annotation)
    paths = []
    truth = {}
    boxes = 0
    for record in coco["images"]:
        width = float(record["width"])
        height = float(record["height"])
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid image size for {record['file_name']}")
        path = TRAIN_ROOT / "visible" / record["file_name"]
        if not path.exists():
            raise FileNotFoundError(path)
        stem = Path(record["file_name"]).stem
        if stem in truth:
            raise ValueError(f"Duplicate validation stem: {stem}")
        paths.append(path)
        classes = defaultdict(list)
        for annotation in by_image.get(record["id"], []):
            x, y, w, h = map(float, annotation["bbox"])
            if w <= 0 or h <= 0:
                continue
            x1 = max(0.0, min(1.0, x / width))
            y1 = max(0.0, min(1.0, y / height))
            x2 = max(0.0, min(1.0, (x + w) / width))
            y2 = max(0.0, min(1.0, (y + h) / height))
            if x1 < x2 and y1 < y2:
                classes[int(annotation["category_id"])].append([x1, y1, x2, y2])
                boxes += 1
        truth[stem] = {cls: np.array(rows, dtype=float) for cls, rows in classes.items()}
    return paths, truth, len(coco["images"]), boxes


def collate(samples, processor):
    images, annotations, auxiliary = zip(*samples)
    batch = processor(list(images), annotations=list(annotations), return_tensors="pt")
    if auxiliary[0] is not None:
        batch["pixel_values"] = torch.cat((batch.pixel_values, torch.stack(auxiliary)), dim=1)
    return batch


def predict(model, processor, split, device, limit=None, benchmark=False, paths=None):
    model.eval()
    if paths is None:
        paths = ensemble.files(split)
    if limit is not None:
        paths = paths[:limit]
    predictions = {}
    times = []
    cuda = device.type == "cuda"
    multimodal = isinstance(model.model.backbone, (MultimodalBackbone, EarlyFusionBackbone))
    if cuda and benchmark:
        torch.cuda.reset_peak_memory_stats(device)
    with torch.inference_mode():
        for index, path in enumerate(paths, start=1):
            with Image.open(path) as image:
                pixels = processor(image.convert("RGB"), return_tensors="pt").pixel_values
            if multimodal:
                pixels = torch.cat((pixels, auxiliary_pixels(path, processor.size).unsqueeze(0)), dim=1)
            pixels = pixels.to(device)
            if cuda and benchmark:
                torch.cuda.synchronize(device)
            started = perf_counter()
            result = processor.post_process_object_detection(model(pixel_values=pixels), threshold=0.001)[0]
            if cuda and benchmark:
                torch.cuda.synchronize(device)
            if benchmark and index > min(20, len(paths) // 5):
                times.append(1000 * (perf_counter() - started))
            coordinates = result["boxes"][:100].clamp(0, 1).cpu().tolist()
            labels = result["labels"][:100].cpu().tolist()
            confidence = result["scores"][:100].cpu().tolist()
            predictions[path.stem] = [
                [label, *box, conf] for label, box, conf in zip(labels, coordinates, confidence)
                if box[0] < box[2] and box[1] < box[3]
            ]
            if benchmark and index % 100 == 0:
                print(f"RT-DETRv2: {index}/{len(paths)}", flush=True)
    if benchmark:
        peak = torch.cuda.max_memory_allocated(device) // 2**20 if cuda else None
        print(f"Inference + postprocess median={np.median(times):.2f} ms p95={np.percentile(times, 95):.2f} ms "
              f"peak_allocated_MiB={peak}", flush=True)
    return predictions


def train(args, model, processor, device):
    multimodal = isinstance(model.model.backbone, MultimodalBackbone)
    early = isinstance(model.model.backbone, EarlyFusionBackbone)
    detail = isinstance(model.model.backbone, RGBDetailBackbone)
    adapter = multimodal or detail
    if args.small_box_loss_weight != 1.0:
        model.loss_function = partial(
            SmallBoxRTDetrForObjectDetectionLoss, small_box_weight=args.small_box_loss_weight,
        )
        print(f"small_box_loss_weight={args.small_box_loss_weight} area_threshold=0.0025 normalized=True", flush=True)
    loader = DataLoader(
        RGBTrain(args.annotations, processor.size if multimodal or early else None),
        batch_size=args.batch, shuffle=True, drop_last=True,
        collate_fn=lambda samples: collate(samples, processor),
    )
    if not len(loader):
        raise ValueError("Batch size exceeds the number of training entries")
    train_coco = json.loads(args.annotations.read_text(encoding="utf-8"))
    val_paths, val_truth, val_images, val_boxes = load_coco_validation(args.val_annotations)
    if len(val_paths) != len(val_truth):
        raise ValueError("Validation image and truth counts differ")
    print(f"training annotations={args.annotations} images={len(train_coco['images'])} "
          f"boxes={len(train_coco['annotations'])}", flush=True)
    print(f"validation annotations={args.val_annotations} images={val_images} boxes={val_boxes}", flush=True)
    val_class_boxes = {NAMES[cls]: sum(len(classes.get(cls, [])) for classes in val_truth.values())
                       for cls in range(len(NAMES))}
    print(f"validation class boxes={json.dumps(val_class_boxes, ensure_ascii=False)}", flush=True)
    old_val_stems = {path.stem for path in ensemble.files("val")}
    sample = next((stem for stem in val_truth if stem not in old_val_stems), None)
    print(f"validation sample={sample} present_in_original_val={sample in old_val_stems}", flush=True)
    num_steps = len(loader) * args.epochs
    if args.max_steps is not None:
        num_steps = min(num_steps, args.max_steps)
    backbone = []
    head = []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            (backbone if name.startswith("model.backbone.") else head).append(parameter)
    if adapter:
        groups = [{"params": backbone, "lr": 3e-4}]
    elif not backbone or not head:
        raise ValueError("Expected separate trainable backbone and detection parameters")
    else:
        groups = [{"params": backbone, "lr": 2.5e-5}, {"params": head, "lr": 1.5e-4}]
    optimizer = torch.optim.AdamW(groups, weight_decay=1e-4)
    warmup = min(150, num_steps // 8)
    def lr_fraction(step):
        if step < warmup:
            return (step + 1) / warmup
        return 1.0 - 0.65 * (step - warmup) / max(1, num_steps - warmup)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_fraction)

    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    truth = val_truth
    args.output.mkdir(parents=True, exist_ok=False)
    best = -1.0
    step = 0
    started = perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        if adapter:
            model.model.backbone.rgb.eval()
            for module in model.modules():
                if isinstance(module, nn.BatchNorm2d) and not any(
                    parameter.requires_grad for parameter in module.parameters(recurse=False)
                ):
                    module.eval()
        for batch in loader:
            step += 1
            inputs = batch.pixel_values.to(device)
            targets = [{name: target[name].to(device) for name in ("class_labels", "boxes")}
                       for target in batch.labels]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                loss = model(pixel_values=inputs, labels=targets).loss
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at step {step}")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.1)
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= previous_scale:
                scheduler.step()
            if step == 1 or step % 50 == 0:
                peak = torch.cuda.max_memory_allocated(device) // 2**20 if amp else None
                print(f"epoch={epoch}/{args.epochs} step={step}/{num_steps} loss={loss.item():.4f} "
                      f"elapsed_s={perf_counter() - started:.1f} peak_allocated_MiB={peak}", flush=True)
            if step == num_steps:
                break

        val = predict(model, processor, "val", device, args.val_limit, paths=val_paths)
        val_truth_subset = {name: truth[name] for name in val}
        score, _ = ensemble.average_precision(val, val_truth_subset)
        ap50, _ = ensemble.average_precision(val, val_truth_subset, np.array([0.5]))
        ap75, _ = ensemble.average_precision(val, val_truth_subset, np.array([0.75]))
        coverage = small_box_coverage(val, val_truth_subset)
        state = {"epoch": epoch, "model": model.state_dict()}
        if args.stride4_tri:
            state["stride4_tri"] = True
        if args.stride4_quad:
            state["stride4_quad"] = True
        if early:
            state["earlyfusion"] = True
        if args.small_box_loss_weight != 1.0:
            state["small_box_loss_weight"] = args.small_box_loss_weight
        if adapter or early or args.small_box_loss_weight != 1.0:
            if adapter:
                state["midfusion"] = multimodal
                state["detail"] = detail
            temporary = args.output / "epoch.tmp"
            torch.save(state, temporary)
            temporary.replace(args.output / f"epoch{epoch}.pt")
        temporary = args.output / "last.tmp"
        torch.save(state, temporary)
        temporary.replace(args.output / "last.pt")
        if score > best:
            best = score
            temporary = args.output / "best.tmp"
            torch.save(state, temporary)
            temporary.replace(args.output / "best.pt")
        print(f"epoch={epoch}/{args.epochs} val={score:.5f} ap50={ap50:.5f} ap75={ap75:.5f} "
              f"{coverage} best={best:.5f} images={len(val)}", flush=True)
        if step == num_steps:
            break
    print(f"Training completed in {perf_counter() - started:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "evaluate"))
    parser.add_argument("--pretrained", type=Path, default=WORK / "external" / "rtdetr-v2-r18")
    parser.add_argument("--annotations", type=Path, default=WORK / "splits-coco-goal" / "train.json")
    parser.add_argument("--val-annotations", type=Path, help="COCO validation file; required when training")
    parser.add_argument("--stride4-tri", action="store_true", help="Use stride-4/8/16 RGB pyramid")
    parser.add_argument("--stride4-quad", action="store_true", help="Add stride-4 while keeping 8/16/32")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=456)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--val-limit", type=int)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--init-checkpoint", type=Path, help="Start a fresh fine-tune from these model weights")
    parser.add_argument("--small-box-loss-weight", type=float, default=1.0,
                        help="Relative L1/GIoU weight for GT area <=0.0025; normalized to preserve loss scale")
    adapter = parser.add_mutually_exclusive_group()
    adapter.add_argument("--midfusion-init", type=Path, help="Train only a new IR/depth branch around this RGB checkpoint")
    adapter.add_argument("--detail-init", type=Path, help="Train only a stride-4 RGB detail adapter around this checkpoint")
    adapter.add_argument("--earlyfusion-init", type=Path, help="Full fine-tune with a zero-initialized 7-channel RGB/IR/depth stem")
    parser.add_argument("--reference-11m", type=Path)
    parser.add_argument("--yolo26m-replacement", type=Path, help="Replace the 960-pixel YOLO26m ensemble member")
    parser.add_argument("--yolo26m-mode", choices=("swap", "large-swap"), default="swap")
    parser.add_argument("--edge-reference", type=Path, help="Native ViT EMA checkpoint for the P2 reference slot")
    parser.add_argument("--edge-config", type=Path)
    parser.add_argument("--edge-upstream", type=Path, default=WORK / "external" / "EdgeCrafter",
                        help="Upstream repository matching the native ViT reference checkpoint")
    parser.add_argument("--edge-reference-mode", choices=("swap", "large-swap"), default="swap")
    parser.add_argument("--replace", choices=("fr768", "p2_960"))
    parser.add_argument("--mode", choices=SLOT_MODES)
    parser.add_argument("--val-predictions", type=Path, help="Export the explicitly selected validation ensemble")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.imgsz < 128 or args.imgsz % 32 or min(args.epochs, args.batch) < 1:
        parser.error("Image size must be a multiple of 32 at least 128; epochs and batch must be positive")
    if any(value is not None and value < 1 for value in (args.val_limit, args.max_steps)):
        parser.error("Step and validation limits must be positive")
    if args.small_box_loss_weight < 1.0:
        parser.error("Small-box loss weight must be at least 1")
    if args.small_box_loss_weight != 1.0 and args.action != "train":
        parser.error("--small-box-loss-weight is a training option recorded in checkpoints")
    if args.output and args.output.exists():
        parser.error("Output already exists")
    if args.action == "train" and not args.output:
        parser.error("Training requires a new output directory")
    if args.action == "train" and args.val_annotations is None:
        parser.error("Training requires --val-annotations")
    if args.action == "evaluate" and args.val_annotations is not None and (
        args.output or args.replace or args.val_predictions
    ):
        parser.error("Grouped validation cannot be combined with packaging or slot replacement")
    adapter_init = args.midfusion_init or args.detail_init
    early_init = args.earlyfusion_init
    if args.init_checkpoint and (args.action != "train" or adapter_init or early_init or args.stride4_tri or args.stride4_quad):
        parser.error("--init-checkpoint is a plain fine-tuning option and cannot be combined with adapters or stride-4")
    if args.stride4_tri and args.stride4_quad:
        parser.error("--stride4-tri and --stride4-quad are mutually exclusive")
    if (adapter_init or early_init) and (args.stride4_tri or args.stride4_quad):
        parser.error("stride-4 pyramid options cannot be combined with adapter initialization")
    if (args.stride4_tri or args.stride4_quad) and args.action == "evaluate" and (
        args.output or args.replace or args.yolo26m_replacement
    ):
        parser.error("stride-4 pyramid options are currently limited to training and grouped validation")
    if adapter_init and args.action != "train":
        parser.error("--midfusion-init and --detail-init are training options")
    if early_init and args.action != "train":
        parser.error("--earlyfusion-init is a training option")
    if args.action == "evaluate" and not args.checkpoint:
        parser.error("Evaluation requires a trained checkpoint")
    if args.action == "evaluate" and args.output and (
        args.output.name != "results.zip" or not args.replace or not args.mode or args.val_limit is not None
    ):
        parser.error("Test packaging requires results.zip, an explicit slot and mode, and no limit")
    if args.action == "evaluate" and args.val_limit is None and not args.reference_11m and args.val_annotations is None:
        parser.error("Full evaluation requires the official reference checkpoint")
    if args.yolo26m_replacement and (args.action != "evaluate" or args.val_limit is not None):
        parser.error("--yolo26m-replacement requires a full ensemble evaluation")
    if args.yolo26m_mode != "swap" and not args.yolo26m_replacement:
        parser.error("--yolo26m-mode requires --yolo26m-replacement")
    if args.val_predictions and (args.action != "evaluate" or args.output or args.val_limit is not None
                                 or not args.replace or not args.mode or args.val_predictions.exists()):
        parser.error("A new --val-predictions file requires full validation with an explicit slot and mode")
    if args.edge_reference and (not args.edge_config or args.action != "evaluate" or args.val_limit is not None):
        parser.error("EdgeCrafter reference requires its config and a full evaluation")
    if args.edge_reference and args.replace == "p2_960" and (
        args.edge_reference_mode != "large-swap" or args.mode != "small-swap"
    ):
        parser.error("For the P2 slot, preserve EdgeCrafter medium/large boxes and replace only the small boxes")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    processor = RTDetrImageProcessor.from_pretrained(
        args.pretrained, local_files_only=True, size={"height": args.imgsz, "width": args.imgsz},
    )
    id2label = dict(enumerate(NAMES))
    label2id = {name: index for index, name in id2label.items()}
    if args.action == "train" and args.stride4_quad:
        model = build_stride4_quad(args.pretrained, id2label, label2id).to(device)
        train(args, model, processor, device)
        return
    if args.action == "train" and args.stride4_tri:
        model = build_stride4_tri(args.pretrained, id2label, label2id).to(device)
        train(args, model, processor, device)
        return
    if args.action == "train" and args.init_checkpoint:
        config = RTDetrV2Config.from_pretrained(args.pretrained, local_files_only=True, id2label=id2label,
                                               label2id=label2id, num_labels=len(NAMES))
        model = RTDetrV2ForObjectDetection(config)
        state = torch.load(args.init_checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"], strict=True)
        print(f"initial checkpoint={args.init_checkpoint} epoch={state.get('epoch')} strict_load=True", flush=True)
        train(args, model.to(device), processor, device)
        return
    if early_init:
        config = RTDetrV2Config.from_pretrained(args.pretrained, local_files_only=True, id2label=id2label,
                                               label2id=label2id, num_labels=len(NAMES))
        model = RTDetrV2ForObjectDetection(config)
        state = torch.load(early_init, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"], strict=True)
        model.model.backbone = EarlyFusionBackbone(model.model.backbone)
        print(f"initial checkpoint={early_init} epoch={state.get('epoch')} strict_load=True "
              "early_fusion=7ch auxiliary_stem_zero=True", flush=True)
        train(args, model.to(device), processor, device)
        return
    if adapter_init:
        config = RTDetrV2Config.from_pretrained(args.pretrained, local_files_only=True, id2label=id2label,
                                               label2id=label2id, num_labels=len(NAMES))
        model = RTDetrV2ForObjectDetection(config)
        state = torch.load(adapter_init, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        model.requires_grad_(False)
        adapter_type = MultimodalBackbone if args.midfusion_init else RGBDetailBackbone
        model.model.backbone = adapter_type(model.model.backbone)
        train(args, model.to(device), processor, device)
        return
    if args.action == "train":
        model = RTDetrV2ForObjectDetection.from_pretrained(
            args.pretrained, local_files_only=True, ignore_mismatched_sizes=True,
            id2label=id2label, label2id=label2id, num_labels=len(NAMES),
        ).to(device)
        train(args, model, processor, device)
        return

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if state.get("stride4_quad"):
        model = build_stride4_quad(args.pretrained, id2label, label2id)
    elif state.get("stride4_tri"):
        model = build_stride4_tri(args.pretrained, id2label, label2id)
    else:
        config = RTDetrV2Config.from_pretrained(
            args.pretrained, local_files_only=True, id2label=id2label, label2id=label2id, num_labels=len(NAMES),
        )
        model = RTDetrV2ForObjectDetection(config)
        if state.get("earlyfusion"):
            model.model.backbone = EarlyFusionBackbone(model.model.backbone)
        elif state.get("midfusion"):
            model.model.backbone = MultimodalBackbone(model.model.backbone)
        elif state.get("detail"):
            model.model.backbone = RGBDetailBackbone(model.model.backbone)
    model.load_state_dict(state["model"])
    if args.val_annotations is not None:
        paths, truth, images, boxes = load_coco_validation(args.val_annotations)
        print(f"validation annotations={args.val_annotations} images={images} boxes={boxes}", flush=True)
        prediction = predict(model.to(device), processor, "val", device, args.val_limit, benchmark=True, paths=paths)
        subset = {name: truth[name] for name in prediction}
        score, _ = ensemble.average_precision(prediction, subset)
        ap50, _ = ensemble.average_precision(prediction, subset, np.array([0.5]))
        ap75, _ = ensemble.average_precision(prediction, subset, np.array([0.75]))
        print(f"grouped validation val={score:.5f} ap50={ap50:.5f} ap75={ap75:.5f} "
              f"{small_box_coverage(prediction, subset)} images={len(prediction)}", flush=True)
        return
    split = "test" if args.output else "val"
    prediction = predict(model.to(device), processor, split, device, args.val_limit, benchmark=True)
    if args.val_limit is not None:
        print(f"Validated predictions for {len(prediction)} images", flush=True)
        return
    edge_reference = None
    if args.edge_reference:
        from evaluate_edgecrafter_trial import predict as predict_edge

        del model
        edge_options = SimpleNamespace(
            upstream=args.edge_upstream, config=args.edge_config,
            checkpoint=args.edge_reference, device=args.device, limit=None,
        )
        edge_reference = (predict_edge(edge_options, split), args.edge_reference_mode)
    evaluate_slot_replacements(args, split, prediction, edge_reference, args.val_predictions,
                               args.yolo26m_replacement, args.yolo26m_mode)


if __name__ == "__main__":
    main()
