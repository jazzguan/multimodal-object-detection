"""Fine-tune a seven-channel Faster R-CNN with a ResNet-50 FPN."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path

import cv2
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from competition import NAMES, TEST_ROOT, TRAIN_ROOT, WEIGHTS_DIR, WORK, checked_pairs
from ensemble import average_precision, labels
from ultralytics.data.multimodal import read_three_modal_image


class ContestDataset(Dataset):
    def __init__(self, split: str, imgsz: int, fraction: float = 1.0) -> None:
        if split == "test":
            self.paths = checked_pairs(TEST_ROOT)
        else:
            paths = (WORK / "splits" / f"{split}.txt").read_text(encoding="utf-8").splitlines()
            self.paths = [Path(path) for path in paths if path]
        self.training = split == "train"
        self.imgsz = imgsz
        if fraction < 1.0:
            self.paths = random.Random(123).sample(self.paths, max(1, round(fraction * len(self.paths))))

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        path = self.paths[index]
        image = read_three_modal_image(path)
        height, width = image.shape[:2]
        ratio = self.imgsz / max(height, width)
        width, height = max(1, round(width * ratio)), max(1, round(height * ratio))
        image = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
        image = torch.from_numpy(image[..., [2, 1, 0, 5, 4, 3, 6]].transpose(2, 0, 1).copy())
        boxes, classes = [], []
        if self.training:
            annotation = TRAIN_ROOT / "labels_clean" / (path.stem + ".txt")
            for line in annotation.read_text(encoding="utf-8").splitlines():
                cls, x, y, w, h = map(float, line.split())
                boxes.append([(x - w / 2) * width, (y - h / 2) * height,
                              (x + w / 2) * width, (y + h / 2) * height])
                classes.append(int(cls) + 1)
            if random.random() < 0.5:
                image = image.flip(-1)
                boxes = [[width - x2, y1, width - x1, y2] for x1, y1, x2, y2 in boxes]
        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor(classes, dtype=torch.int64),
        }
        return path.stem, image, target


def collate(samples):
    return tuple(zip(*samples))


def create_model(imgsz: int, pretrained: bool):
    weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    model = fasterrcnn_resnet50_fpn_v2(
        weights=weights if pretrained else None, weights_backbone=None,
        min_size=imgsz, max_size=imgsz, box_detections_per_img=100, box_score_thresh=0.001,
        image_mean=[0.485, 0.456, 0.406, 0.5, 0.5, 0.5, 0.2],
        image_std=[0.229, 0.224, 0.225, 0.25, 0.25, 0.25, 0.25],
    )
    original_stem = model.backbone.body.conv1
    stem = torch.nn.Conv2d(7, original_stem.out_channels, kernel_size=7, stride=2, padding=3, bias=False)
    old_head = model.roi_heads.box_predictor
    head = FastRCNNPredictor(old_head.cls_score.in_features, len(NAMES) + 1)
    if pretrained:
        categories = weights.meta["categories"]
        shared_labels = {"person": "person", "boat": "boat", "car": "car", "bicycle": "bicycle", "ball": "sports ball"}
        source_indices = [(0, 0)] + [(NAMES.index(name) + 1, categories.index(coco_name))
                                      for name, coco_name in shared_labels.items()]
        with torch.no_grad():
            stem.weight[:, :3].copy_(original_stem.weight)
            stem.weight[:, 3:6].copy_(original_stem.weight * 0.05)
            stem.weight[:, 6:7].copy_(original_stem.weight.mean(1, keepdim=True) * 0.05)
            for dest, source in source_indices:
                head.cls_score.weight[dest].copy_(old_head.cls_score.weight[source])
                head.cls_score.bias[dest].copy_(old_head.cls_score.bias[source])
                head.bbox_pred.weight[4 * dest:4 * dest + 4].copy_(old_head.bbox_pred.weight[4 * source:4 * source + 4])
                head.bbox_pred.bias[4 * dest:4 * dest + 4].copy_(old_head.bbox_pred.bias[4 * source:4 * source + 4])
    model.backbone.body.conv1 = stem
    model.roi_heads.box_predictor = head
    return model


@torch.inference_mode()
def predict(model, loader, device, amp):
    model.eval()
    predictions = {}
    for names, images, _ in loader:
        tensors = [image.to(device, non_blocking=True).float().div_(255) for image in images]
        with torch.autocast(device.type, enabled=amp):
            outputs = model(tensors)
        for name, image, output in zip(names, images, outputs):
            h, w = image.shape[-2:]
            xyxy = (output["boxes"].float().cpu() / torch.tensor([w, h, w, h])).clamp_(0, 1).tolist()
            predictions[name] = [
                [int(cls) - 1, *box, float(prob)]
                for cls, box, prob in zip(output["labels"].cpu(), xyxy, output["scores"].cpu())
            ]
    return predictions


def predict_checkpoint(weights: Path, split: str, imgsz: int, device: str):
    accelerator = torch.device(f"cuda:{device}" if device.isdecimal() else device)
    model = create_model(imgsz, pretrained=False)
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    model.to(accelerator)
    loader = DataLoader(ContestDataset(split, imgsz), batch_size=1, collate_fn=collate)
    return predict(model, loader, accelerator, accelerator.type == "cuda")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="rgbdt-faster-rcnn-768-pilot")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--imgsz", type=int, default=768)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--fraction", type=float, default=1.0)
    parser.add_argument("--val-fraction", type=float, default=1.0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--gpu-memory-fraction", type=float)
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()
    if not 0 < args.fraction <= 1 or not 0 < args.val_fraction <= 1 or args.epochs < 1:
        parser.error("Fractions must be in (0, 1] and epochs must be positive")

    random.seed(123)
    torch.manual_seed(123)
    cv2.setNumThreads(0)
    device = torch.device(args.device)
    amp = device.type == "cuda"
    if args.gpu_memory_fraction is not None:
        if not amp or not 0 < args.gpu_memory_fraction <= 1:
            parser.error("--gpu-memory-fraction requires CUDA and a value in (0, 1]")
        torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction, device)
    train_data = ContestDataset("train", args.imgsz, args.fraction)
    val_data = ContestDataset("val", args.imgsz, args.val_fraction)
    loader_options = {"num_workers": args.workers, "collate_fn": collate, "pin_memory": amp,
                      "persistent_workers": args.workers > 0}
    train_loader = DataLoader(train_data, batch_size=args.batch, shuffle=True, **loader_options)
    val_loader = DataLoader(val_data, batch_size=args.batch, **loader_options)
    truth = labels()
    truth = {path.stem: truth[path.stem] for path in val_data.paths}

    run = WEIGHTS_DIR / args.name
    (run / "weights").mkdir(parents=True, exist_ok=False)
    model = create_model(args.imgsz, not args.no_pretrained).to(device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.0003)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    total_steps = args.epochs * len(train_loader)
    warmup = min(500, max(1, total_steps // 10))

    def schedule(step: int) -> float:
        if step < warmup:
            return 0.1 + 0.9 * step / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.1 + 0.45 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    best = -1.0
    print(f"Faster R-CNN on {device}: {len(train_data)} training entries and {len(val_data)} validation images", flush=True)
    with (run / "results.csv").open("w", newline="", encoding="utf-8") as results:
        writer = csv.writer(results)
        writer.writerow(["epoch", "train/loss", "metrics/mAP50-95(B)"])
        for epoch in range(1, args.epochs + 1):
            model.train()
            total_loss = 0.0
            for step, (_, images, targets) in enumerate(train_loader, start=1):
                inputs = [image.to(device, non_blocking=True).float().div_(255) for image in images]
                targets = [{key: value.to(device, non_blocking=True) for key, value in target.items()} for target in targets]
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device.type, enabled=amp):
                    loss = sum(model(inputs, targets).values())
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite training loss at epoch {epoch}, step {step}")
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                total_loss += float(loss.detach())
                if step % 50 == 0 or step == len(train_loader):
                    print(f"Epoch {epoch}/{args.epochs} batch {step}/{len(train_loader)} loss {total_loss / step:.4f}", flush=True)
            predictions = predict(model, val_loader, device, amp)
            mean_ap, class_ap = average_precision(predictions, truth)
            writer.writerow([epoch, f"{total_loss / len(train_loader):.6f}", f"{mean_ap:.6f}"])
            results.flush()
            print(f"Epoch {epoch}/{args.epochs} validation mAP50-95 {mean_ap:.6f}", flush=True)
            if mean_ap > best:
                best = mean_ap
                torch.save({"model": model.state_dict(), "imgsz": args.imgsz, "epoch": epoch}, run / "weights" / "best.pt")
                (run / "best-val-predictions.json").write_text(json.dumps(predictions, separators=(",", ":")), encoding="utf-8")
                print("Per-class AP", dict(zip(NAMES, [round(score, 4) for score in class_ap])), flush=True)


if __name__ == "__main__":
    main()
