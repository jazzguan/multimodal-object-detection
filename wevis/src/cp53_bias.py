"""Measure systematic coordinate errors on held-out train images, by source and size."""
import numpy as np
from cp45_panels import H2,truth,read,BUILD,CACHE,arr,dump,WV,iou
from cp25_geometry import corners

def src(n):
    # Descriptive strata for a train-only audit. Never supplied to a detector.
    if n.startswith('shuming_'):return 'S'
    if n.startswith('hehe_'):return 'H'
    if '_' in n:return 'long'
    return 'hd' if len(n)==6 else 'sd'

def examples(p,gt,meta):
    out=[]
    for n in sorted(p):
        g=gt[n];b=arr(p[n]);size=np.array(meta[n]['size']);m=iou(b,g)*(b[:,None,0]==g[None,:,0]);taken=set()
        for row,ov in zip(b,m):
            if len(ov)==0 or ov.max()<.50:continue
            j=ov.argmax()
            if j in taken:continue
            taken.add(j);r=g[j];w,h=r[3:]*size;xy=corners(r[None,1:])*np.tile(size,2)
            d=(corners(row[None,1:5])*np.tile(size,2)-xy)[0]
            det=src(n) if abs(xy-xy.round()).max()<=.006 else 'floating'
            out.append((n,det,int(r[0]),float(np.sqrt(w*h)),[w,h],d,ov[j]))
    return out

def report():
    gt=truth();meta=read(CACHE/'holdout.json')['images'];r={}
    for title,path in [('orig',BUILD/'fold0/two400.json'),('h2',H2/'val19.json'),('vlm',WV/'fold0/vlm_cp21b_cp9_val400.json'),('cp25',BUILD/'cp45/cp25-two400.json')]:
        rows=examples(read(path),gt,meta);r[title]={}
        for key,sel in [('all',rows)]+[(k,[z for z in rows if z[1]==k]) for k in ['hd','long','sd','S','H','floating']]+[(str(k),[z for z in rows if z[2]==k]) for k in range(12)]+[(str(lo)+'px',[z for z in rows if lo<=z[3]<hi]) for lo,hi in [(0,20),(20,40),(40,80),(80,160),(160,1e5)]]:
            if not sel:continue
            dim=np.tile(np.array([z[4] for z in sel]),2);d=np.array([z[5] for z in sel]);ov=[z[6] for z in sel]
            res=dict(n=len(sel),ious=np.percentile(ov,[10,50,90]).tolist(),px=np.median(d,0).tolist(),rel=np.median(d/dim,0).tolist(),mae=np.median(abs(d),0).tolist());r[title][key]=res
            if title=='orig' or key in ['all','0px','160px']:print(title,key,len(sel),round(np.median(ov),3),np.round(res['px'],2),'rel%',np.round(np.array(res['rel'])*100,1))
    dump(BUILD/'cp53/audit.json',r)
if __name__=='__main__':report()
