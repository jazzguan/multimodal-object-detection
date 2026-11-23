"""Fine-tune DEIMv2 with box errors measured relative to small person targets."""

from pathlib import Path
import runpy
import sys

import torch
from torch.nn import functional as F

from prepare_deimv2_trial import load_upstream


def register_criterion():
    upstream = Path(__file__).resolve().parent / "external" / "DEIMv2"
    load_upstream(upstream)
    from engine.core import register
    from engine.deim.deim_criterion import DEIMCriterion

    class RelativeSmallPersonCriterion(DEIMCriterion):
        def loss_boxes(self, outputs, targets, indices, num_boxes, boxes_weight=None):
            losses = super().loss_boxes(outputs, targets, indices, num_boxes, boxes_weight)
            predicted = outputs["pred_boxes"][self._get_src_permutation_idx(indices)]
            target = torch.cat([sample["boxes"][match] for sample, (_, match) in zip(targets, indices)])
            labels = torch.cat([sample["labels"][match] for sample, (_, match) in zip(targets, indices)])
            size = target[:, 2:]
            selected = (labels == 0) & (size.prod(dim=1) <= 0.0025)
            divisor = size.clamp_min(4 / 896).repeat(1, 2)
            relative = (predicted.float() - target.float()) / divisor
            error = F.smooth_l1_loss(relative, torch.zeros_like(relative), beta=0.2, reduction="none").sum(dim=1)
            losses["loss_bbox"] += 0.02 * (error * selected).sum() / num_boxes
            return losses

    globals()[RelativeSmallPersonCriterion.__name__] = RelativeSmallPersonCriterion
    register()(RelativeSmallPersonCriterion)
    return upstream


if __name__ == "__main__":
    upstream = register_criterion()
    if "--preflight" in sys.argv:
        sys.argv.remove("--preflight")
        entry = Path(__file__).resolve().with_name("preflight_deimv2_resolution.py")
    else:
        entry = upstream / "train.py"
    sys.argv[0] = str(entry)
    runpy.run_path(str(entry), run_name="__main__")
