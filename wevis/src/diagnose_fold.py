"""Select and visualize the 20 highest-error Fold 0 images per requested class."""
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import linear_sum_assignment

from compare_vlm import heldout, write_json
from data import CLASS_NAMES, _read_labels
from detection_reward import pair_iou
from run_cp7a import cached, rows

ROOT=Path("runs/cp8a/diagnosis")


def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    os.environ["WEVIS_FOLD_DATA"]="runs/cp6-folds/fold0"
    names,data=heldout()
    records=cached(Path("runs/cp6/fold0/normal"),"val",names)
    for cls in (0,4):
        cases=[]
        for name,record in zip(names,records,strict=True):
            gt=_read_labels(data[name][3]).numpy()
            gt=gt[gt[:,0]==cls]
            if not len(gt):
                continue
            pred=np.array([b for b in rows(record,False,False) if b[0]==cls]).reshape(-1,6)
            overlaps=pair_iou(pred,gt)
            ri,ci=linear_sum_assignment((overlaps>=.5)*(1+min(overlaps.shape))+overlaps,maximize=True)
            hits=int((overlaps[ri,ci]>=.5).sum())
            cases.append(dict(name=name,gt=gt.tolist(),pred=pred.tolist(),missed=len(gt)-hits,
                              extra=len(pred)-hits,matched=hits))
        cases.sort(key=lambda c:(-c["missed"]-c["extra"],-c["missed"],c["name"]))
        selected=cases[:20]
        write_json(ROOT/(CLASS_NAMES[cls]+".json"),selected)
        for page in range(4):
            sheet=Image.new("RGB",(960,5*290),"white")
            draw=ImageDraw.Draw(sheet)
            for idx,c in enumerate(selected[5*page:5*page+5]):
                with Image.open(data[c["name"]][0]) as im:
                    image=im.convert("RGB").resize((480,270))
                for side,key in enumerate(("gt","pred")):
                    x0,y0=side*480,idx*290
                    sheet.paste(image,(x0,y0))
                    for _,x,y,w,h,*_ in c[key]:
                        draw.rectangle((x0+(x-w/2)*480,y0+(y-h/2)*270,
                                        x0+(x+w/2)*480,y0+(y+h/2)*270),
                                       outline="lime" if side==0 else "red",width=2)
                    draw.text((x0+4,y0+272),f"{key} {len(c[key])}  {c['name']}",fill="black")
            sheet.save(ROOT/f"{CLASS_NAMES[cls]}-{page}.jpg",quality=91)


if __name__=="__main__":
    main()
