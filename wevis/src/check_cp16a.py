"""Check actual Fold 0 image shapes, flip equivalence and processor context on CPU."""
import random
from unittest.mock import patch

import torch
from PIL import Image, ImageOps
from transformers import AutoProcessor

from augment_wevis import training_sample
from compare_vlm import write_json
from run_cp16a import FOLD, MODEL, ROOT, read
from train_wevis import prepare
from vision_pilot import load_views


def main():
    processor = AutoProcessor.from_pretrained(MODEL,local_files_only=True)
    sample = {}
    for row in read(FOLD/"val.json"):
        with Image.open(row["images"][0]) as im:
            sample.setdefault(im.size,row)
    assert set(sample)=={(640,360),(1920,1080)}
    result = []
    original_to = torch.Tensor.to
    def cpu_to(tensor,*args,**kwargs):
        if args and args[0]=="cuda":
            return tensor
        return original_to(tensor,*args,**kwargs)
    for size,row in sample.items():
        for rgb,sensor in ((1600,960),(1920,896),(1280,960)):
            images = load_views(row["images"],rgb,sensor)
            flipped,_ = training_sample(row,[],edge=rgb,sensor_edge=sensor,operations=["flip"],rng=random.Random(1))
            for im,flip,edge in zip(images,flipped,(rgb,sensor,sensor),strict=True):
                width = min(size[0],edge)
                assert im.size==flip.size==(width,round(size[1]*width/size[0]))
                assert flip.tobytes()==ImageOps.mirror(im).tobytes()
            with patch.object(torch.Tensor,"to",cpu_to),patch("transformers.feature_extraction_utils.BatchFeature.to",lambda batch,*args,**kwargs:batch):
                batch,answer = prepare(processor,row,rgb,sensor_edge=sensor)
            length = batch.input_ids.shape[1]-answer.numel()
            assert length+2048<=8192
            result.append(dict(original=size,rgb=rgb,sensor=sensor,sizes=[im.size for im in images],
                               prompt_tokens=length,max_retry_tokens=2048,max_model_len=8192))
    write_json(ROOT/"preflight.json",result)


if __name__=="__main__":
    main()
