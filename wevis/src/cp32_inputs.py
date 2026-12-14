"""Grounding prompts on RGB, thermal and depth views; 3-D RoPE kept intact."""
import sys, json
from pathlib import Path
from cp22_data import ROOT,BUILD,SPLIT,split,sha,dump,labels
sys.path.insert(0,str(BUILD/'deps32'))
import numpy as np
import torch
from transformers import AutoProcessor,AutoConfig
from data import CLASS_NAMES
from vision_pilot import load_views
from augment_wevis import pseudocolor
from sft_data import format_boxes,prompt_for

BASE=ROOT/'work/external/wevis-one-2b'
MODES=('visible','infrared','depth')


def processor():
    proc=AutoProcessor.from_pretrained(BASE,local_files_only=True)
    tok=proc.tokenizer
    ids=tok.convert_tokens_to_ids([f'<{i}>' for i in range(1001)])
    if ids!=list(range(151669,152670)):raise ValueError('Unexpected tokenizer')
    return proc


def views(image,edge=1536,sensor=640,flip=False,color=True,test=False):
    root=ROOT/'data'/('Test1000' if test else 'Train2000')
    imgs=load_views([root/s/image for s in MODES],edge,sensor)
    if color:imgs=pseudocolor(imgs)
    imgs=[v.convert('RGB') for v in imgs]
    if flip:
        from PIL import Image
        imgs=[v.transpose(Image.Transpose.FLIP_LEFT_RIGHT) for v in imgs]
    return imgs


def target(name,flip=False,order=None):
    g=np.unique(labels(name),axis=0).astype(float)
    if flip:g[:,1]=1-g[:,1]
    groups=format_boxes(g).split(', ')
    assert len(groups)==len(CLASS_NAMES)
    if order is not None:groups=[groups[c] for c in order]
    return ', '.join(groups)+'<|im_end|>'


SHA='5a843ab41b29946a712608a8f27e04149c5923d979d93973dac14ca4565f5f9e'
COORD=151669


def load_model():
    from transformers import Qwen3VLForConditionalGeneration as Net
    model,info=Net.from_pretrained(BASE,local_files_only=True,dtype=torch.bfloat16,
                  attn_implementation='sdpa',output_loading_info=True)
    if any(info.values()):raise ValueError(str(info))
    assert sum(p.numel() for p in model.parameters())==2441744384
    return model.eval().requires_grad_(False)


def prompt(proc,order=None):
    order=tuple(range(12) if order is None else order)
    if not hasattr(proc,'_competition_prompts'):proc._competition_prompts={}
    if order in proc._competition_prompts:return proc._competition_prompts[order]
    message=[{'type':'image'} for _ in MODES]+[{'type':'text','text':prompt_for([CLASS_NAMES[c] for c in order])}]
    prefix=proc.apply_chat_template([{'role':'user','content':message}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
    proc._competition_prompts[order]=prefix
    return prefix


def prepare(proc,image,**kw):
    images=views(image,**kw)
    pack=proc(text=[prompt(proc)],images=images,return_tensors='pt')
    assert len(pack['image_grid_thw'])==3
    return pack


def text(proc,grid,order=None,answer=None):
    prompt_ids=proc.tokenizer(prompt(proc,order),add_special_tokens=False).input_ids
    ids=[];i=0
    for v in prompt_ids:
        if v==151655:
            ids.extend([v]*(int(grid[i].prod())//4));i+=1
        else:ids.append(v)
    assert i==len(grid)==3
    a=[] if answer is None else proc.tokenizer(answer,add_special_tokens=False).input_ids
    seq=torch.tensor([ids+a],dtype=torch.long)
    return seq,(seq==151655).int(),len(ids)
