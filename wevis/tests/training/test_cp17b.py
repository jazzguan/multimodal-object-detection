"""Offline CPU regressions for CP17 training and YOLO view geometry."""
import math
import sys
import unittest
from io import BytesIO
from unittest.mock import Mock, patch

from PIL import Image
import torch
from torch import nn
from torchvision.ops import box_convert

import infer_cp17a
import train_cp17a as train
from cp17_detector import ASSETS, Detector, batch, content_rect, yolo_size
from cp17_yolo import DetectionModel, DEFAULT_CFG, YoloDetector, YoloLoss, build


def defaults(family):
    with patch.object(sys, "argv", ["train", "--dry-run"]), patch.object(train, "dry_run") as dry:
        train.main(family)
    return dry.call_args.args[0]


class TrainingTest(unittest.TestCase):
    def test_deim_legacy(self):
        args = defaults("a")
        self.assertEqual((args.size, args.backbone_lr, args.lr, args.sensor_lr, args.close_mosaic),
                         (1280, 1.25e-5, 1.5e-4, 5e-4, 4))
        rgb = nn.Module()
        rgb.dinov3 = nn.Linear(4, 4)
        rgb.head = nn.Linear(4, 3)
        rgb.head.bias.requires_grad_(False)
        model = Detector(rgb, False)
        opt = train.optimizer(model, args)
        expected = {}
        for name, p in model.named_parameters():
            if p.requires_grad:
                rate = 5e-4 if name.startswith("sensor.") else 1.25e-5 if "dinov3" in name else 1.5e-4
                expected.setdefault((rate, 0. if p.ndim <= 1 else .000125), []).append(id(p))
        self.assertEqual([(g["base_lr"], g["weight_decay"], list(map(id, g["params"])))
                          for g in opt.param_groups], [(lr, wd, ids) for (lr, wd), ids in expected.items()])
        args.clip_grad_norm = 10.
        def backward(*unused):
            rgb.head.weight.sum().backward()
            return 1.
        with patch.object(train, "accumulate", backward):
            train.update(model, None, opt, Mock(), None, None, args, 0, 1., "cpu")
        self.assertAlmostEqual(rgb.head.weight.grad.norm().item(), .1, places=6)

    def test_clip_log(self):
        args = defaults("b")
        args.clip_grad_norm = 4.
        stats = train.epoch_stats([(10., .4), (2., .6), (4., .2)], train.clip_limit(args))
        self.assertEqual(stats, dict(grad_norm_median=4., clip_grad_norm=4.,
                                     clip_hit_rate=1/3, sensor_update_norm_median=.4))

    def test_rect_geometry(self):
        self.assertEqual(yolo_size("1280x1280"), 1280)
        self.assertEqual(content_rect(dict(width=1920, height=1080), yolo_size("1536x864")),
                         (0, 0, 1536, 864))
        with self.assertRaises(ValueError):
            yolo_size("384x216")
        size = (384, 224)
        for width in (160, 101):
            paths = dict(width=width, height=90)
            for key in ("visible", "infrared", "depth"):
                paths[key] = BytesIO()
                Image.new("L", (width, 90), 255).save(paths[key], "PNG")
            box = [.36, .48, .27, .13]
            x, gt = batch([("img", paths, [[2, *box]])], size, yolo=True)
            rect = content_rect(paths, size)
            l, t, w, h = rect
            self.assertEqual(x.shape, (1, 6, 224, 384))
            self.assertTrue((x[:, :, t:t+h, l:l+w] == 1).all())
            self.assertEqual(x.sum().item(), w*h*6)
            for flip in (False, True):
                centers = gt[0]["boxes"][0] * torch.tensor(size*2)
                if flip:
                    centers[0] = size[0]-centers[0]
                out = (torch.cat((centers, torch.ones(1))).view(1, 5, 1),)
                corners, _, _ = YoloDetector.decode_view(None, out, size, flip, rect)
                actual = box_convert(corners, "xyxy", "cxcywh")[0]
                self.assertLess((actual-torch.tensor(box)).abs().max().item(), 1e-6)

    def test_yolo11x_update_and_ablation(self):
        args = defaults("b")
        self.assertEqual((args.size, args.clip_grad_norm), (1280, 10.))
        args.neck_lr, args.head_lr = 2e-4, 3e-4
        if (ASSETS / "pretrained/yolo11x.pt").exists():
            model, _ = build(False)
        else:
            net = DetectionModel("yolo11x.yaml", nc=12, verbose=False)
            net.args = DEFAULT_CFG
            model = YoloDetector(net, False)
        opt = train.optimizer(model, args)
        rates = dict(backbone=1.25e-5, neck=2e-4, head=3e-4, sensor=5e-4)
        assigned = {}
        for group in opt.param_groups:
            self.assertEqual(group["base_lr"], rates[group["role"]])
            for p in group["params"]:
                self.assertNotIn(id(p), assigned)
                assigned[id(p)] = group["role"]
        self.assertEqual(set(assigned), {id(p) for p in model.parameters() if p.requires_grad})
        for name, p in model.named_parameters():
            if p.requires_grad:
                idx = int(name.split(".")[2])
                role = ("sensor" if ".sensor." in name else "backbone" if idx <= 10
                        else "neck" if idx < 23 else "head")
                self.assertEqual(assigned[id(p)], role)
        x = torch.rand(1, 6, 224, 384)
        gt = [dict(labels=torch.tensor([1]), boxes=torch.tensor([[.4, .5, .25, .3]]))]
        self.assertEqual(model.sensor(x[:, 3:]).abs().max().item(), 0.)
        args.amp = "off"
        stats = []
        # ARM float32 norm reductions drift across 57M weights. Verify the
        # actual scale in float64 against the norm reported by PyTorch.
        def norm64():
            return torch.stack([p.grad.double().norm() for p in model.parameters()
                                if p.grad is not None]).norm().item()

        clip = torch.nn.utils.clip_grad_norm_
        before = []
        def record_norm(*values, **kwargs):
            before.append(norm64())
            return clip(*values, **kwargs)

        with patch.object(torch.nn.utils, "clip_grad_norm_", record_norm):
            loss, grads = train.update(model.train(), YoloLoss(model), opt, Mock(), x, gt,
                                       args, 0, 1., "cpu", stats)
        self.assertTrue(math.isfinite(loss))
        self.assertTrue(grads and all(math.isfinite(v) and v > 0 for v in grads.values()))
        self.assertGreater(stats[0][1], 0.)
        expected = before[0] * min(1., 10. / (stats[0][0] + 1e-6))
        self.assertAlmostEqual(norm64(), expected, places=5)
        self.assertTrue(math.isclose(before[0], stats[0][0], rel_tol=1e-4))
        model.eval()
        with torch.no_grad():
            ref = model.rgb(x[:, :3])[0]
            self.assertFalse(torch.equal(model(x)[0], ref))
            argv = ["infer", "--zero-sensor", "--device", "cpu", "--checkpoint", "unused",
                    "--sizes", "384x224", "--output", "unused", "--split", "test"]
            with patch.object(sys, "argv", argv), patch.object(infer_cp17a, "load_detector",
                    return_value=(model, {"fold": 0})), patch.object(infer_cp17a, "Samples"), \
                    patch.object(infer_cp17a, "predict") as predict, patch.object(infer_cp17a, "write_cache"):
                infer_cp17a.main("b")
            self.assertEqual(predict.call_args.args[2], [(384, 224)])
            self.assertEqual((model(x)[0]-ref).abs().max().item(), 0.)
