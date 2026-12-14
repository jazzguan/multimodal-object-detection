"""Class-preserving recovery of secondary detections. No boxes synthesized."""
import numpy as np
from cp45_panels import arr, read, truth, iou, evaluate, BUILD, H2, DEST, WV, dump


def recovery(rows, proposals, cap=.88, penalty=.022, max_add=18, minimum=.15, low_only=False):
    p=arr(rows);q=arr(proposals);q=q[q[:,5]>=minimum]
    if not len(q) or len(rows)>=100:return rows
    overlaps=iou(q,p)*(q[:,None,0]==p[None,:,0]);secondary=[]
    picks=overlaps.max(1,initial=0)
    for r,hit,ov in zip(q,picks,overlaps,strict=True):
        if hit>cap:continue
        peak=(ov*p[:,5]).max(initial=0)
        s=r[5]**1.4*(.25+.75*r[5])*(1.-hit**2)**.7
        # A real detection seen independently of a confident primary hypothesis
        # can still have a useful alternative location; assign a lower rank.
        if low_only:s*=np.exp(-5*peak)
        if s>0:secondary.append([*r[:5],float(s*penalty)])
    return sorted(rows+sorted(secondary,key=lambda z:-z[5])[:min(max_add,100-len(rows))],key=lambda z:-z[5])


def summary(p,q,g):
    b=evaluate(p,g);s=evaluate(q,g)
    cols=['primary','alternative','ap50','ap75','ap90']
    return dict(mAP=s['primary'],diff=[s[k]-b[k] for k in cols],cls={i:t['ap'][0]-b['per_class'][i]['ap'][0] for i,t in s['per_class'].items()},added=sum(len(q[n])-len(p[n]) for n in p))


def run():
    g=truth();h=read(H2/'cp37-e19-tiles.json');o={}
    for tag in ('two400','three53'):
        for title,base in [('orig',BUILD/'fold0'/f'{tag}.json'),('strong',DEST/f'strong-{tag}.json')]:
            src=read(base);b=evaluate(src,g)
            for kind,opt in [('distant',dict(cap=.52)),('diverse',dict()),('late',dict(penalty=.0004)),('loose',dict(penalty=.075))]:
                pred={n:recovery(v,h[n],**opt) for n,v in src.items()};s=evaluate(pred,g)
                cols=['primary','alternative','ap50','ap75','ap90'];diff=[s[k]-b[k] for k in cols]
                d=dict(mAP=s['primary'],diff=diff,cls={i:t['ap'][0]-b['per_class'][i]['ap'][0] for i,t in s['per_class'].items()},added=sum(len(pred[n])-len(src[n]) for n in src))
                print(tag,title,kind,d['added'],round(d['mAP'],6),np.round(diff,5),flush=True)
                o[f'{tag}/{title}/{kind}']=d;dump(DEST/'rescue.json',o)
if __name__=='__main__':run()
