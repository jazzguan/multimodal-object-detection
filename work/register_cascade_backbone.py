"""Register MMClassification's ConvNeXt in the bundled MMDetection process."""

from mmcv.cnn import NORM_LAYERS


existing = NORM_LAYERS.get("LN2d")
if existing is not None and existing.__module__ == "projects.models.norm":
    # Co-DETR's project imports register a different layer under the same name.
    NORM_LAYERS.module_dict.pop("LN2d")

from mmcls import models  # noqa: E402,F401
