"""Build five scene-proxy folds from official training images, filenames and labels."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from compare_vlm import write_json
from main import open_dataset
from data import CLASS_NAMES,_read_labels
from sft_data import format_boxes


def folds(output, audit):
    # Building the first split must not depend on older training checkpoints.
    dataset = open_dataset(Path("data/Train2000"), 640, labeled=True)
    data = dict(zip(dataset.names, dataset.samples, strict=True))
    if len(data) != 2000:
        raise ValueError("Expected exactly 2000 training triplets")
    names=sorted(data)
    parent=list(range(len(names)))
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    def join(i,j):
        a,b=find(i),find(j)
        parent[max(a,b)]=min(a,b)
    family={}
    known={r["name"]:r["filename_group"] for r in json.loads(audit.read_text())["images"]}
    if set(known)!=set(names):
        raise ValueError("Unexpected scene-audit names")
    thumbnails=[]
    targets=[]
    for i,n in enumerate(names):
        group=known[n]
        if group:
            join(i,family.setdefault(group,i))
        with Image.open(data[n][0]) as im:
            thumbnails.append(np.array(im.convert("RGB").resize((24,14)),dtype=np.int16).flatten())
        targets.append(_read_labels(data[n][3]).tolist())
    # Near duplicates sometimes receive unrelated or purely numeric stems.
    # Join them across the complete training collection before stratifying.
    thumbs=np.stack(thumbnails)
    visual_pairs=0
    for i in range(1,len(names)):
        distances=np.abs(thumbs[:i]-thumbs[i]).mean(axis=1)
        close=np.flatnonzero(distances<=4.)
        for j in close:
            join(i,int(j))
        visual_pairs+=len(close)
    groups=defaultdict(list)
    for i in range(len(names)):
        groups[find(i)].append(i)
    classes=np.array([np.bincount([int(r[0]) for r in rows],minlength=12) for rows in targets])
    desired=classes.sum(axis=0)/5
    def rarity(g):
        return np.max(classes[g].sum(axis=0)/np.maximum(desired,1))
    balance=np.zeros((5,13))
    target=np.append(desired,len(names)/5)
    assignment={}
    for group in sorted(groups.values(),key=lambda g:(-rarity(g),-len(g),g[0])):
        counts=np.append(classes[group].sum(axis=0),len(group))
        # Minimize the increase in squared imbalance, with extra weight on image count.
        diff=(((balance+counts-target)/np.maximum(target,1))**2-
              ((balance-target)/np.maximum(target,1))**2)
        f=int((diff[:,:12].sum(axis=1)+4*diff[:,12]).argmin())
        balance[f]+=counts
        for i in group:
            assignment[names[i]]=f
    metadata=[]
    for i,n in enumerate(names):
        metadata.append(dict(name=n,scene_group=names[find(i)],fold=assignment[n]))
    stats=dict(groups=len(groups),largest=max(map(len,groups.values())),near_duplicate_pairs=visual_pairs,
               distance="24x14 RGB thumb mean absolute channel difference <= 4/255",
               class_order=CLASS_NAMES,fold_class_box_counts=balance[:,:12].astype(int).tolist(),
               fold_counts=balance[:,12].astype(int).tolist(),images=metadata)
    write_json(output/"groups.json",stats)
    for f in range(5):
        partitions={"train":[],"val":[]}
        for i,n in enumerate(names):
            split="val" if assignment[n]==f else "train"
            partitions[split].append(dict(name=n,images=[p.as_posix() for p in data[n][:3]],
                                          answer=format_boxes(targets[i])))
        if not all(partitions.values()):
            raise ValueError("Empty fold")
        for split,rows in partitions.items():
            write_json(output/f"fold{f}"/(split+".json"),rows)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--output",type=Path,default=Path("runs/cp6-folds"))
    cli.add_argument("--audit",type=Path,default=Path("split-groups.json"))
    args=cli.parse_args()
    folds(args.output,args.audit)
