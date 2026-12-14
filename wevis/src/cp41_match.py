"""Nearby labelled object appearance as a class-conditioned localization cue.

Only training examples enter memory. At inference each proposal is measured
against the memory, with photometric normalization and a four-DOF warp.
"""
import cv2,numpy as np,json,time,os
from concurrent.futures import ThreadPoolExecutor
from cp22_data import BUILD,CACHE,split,dump,sha,SPLIT,labels
D=BUILD/'cp41'
SIDE=80


def chip(im,row):
    x,y,w,h=row[1:5]*np.tile(im.shape[1::-1],2);sx,sy=w*2/SIDE,h*2/SIDE
    mat=np.array([[sx,0,x-.5-sx*(SIDE-1)*.5],[0,sy,y-.5-sy*(SIDE-1)*.5]],np.float32)
    a=cv2.warpAffine(im,mat,(SIDE,SIDE),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)
    return np.dstack([cv2.cvtColor(a[:,:,:3],cv2.COLOR_RGB2GRAY),a[:,:,3:]])


def library(names):
    def one(n):
        im=np.load(CACHE/(n+'.npy'),mmap_mode='r');b=np.unique(labels(n),axis=0)
        return b,np.stack([chip(im,r) for r in b]) if len(b) else np.empty((0,SIDE,SIDE,3),np.uint8)
    out={};st=time.time()
    with ThreadPoolExecutor(4) as w:
        for n,(b,c) in zip(names,w.map(one,names),strict=True):out[n]=(b,c)
    print('built memory',len(names),sum(len(b) for b,c in out.values()),round(time.time()-st,1),flush=True)
    return out


def normalize(a):
    a=a.astype('f');a-=a.mean((0,1));return a/(a.std((0,1))+5)


def distance(a,b):
    g=normalize(a);x=normalize(b)
    s=(g*x).mean((0,1));z=np.sqrt((g*g).mean((0,1))*(x*x).mean((0,1)))
    return float(np.dot(s,[1,.48,.20])/(.03+np.dot(z,[1,.48,.20])))


def align(a,b):
    # input a is the query; b is a template crop from a labelled training image.
    g,h=normalize(a),normalize(b);idx=0 if min(g[:,:,0].std(),h[:,:,0].std())>.40 else 1
    aa=g[:,:,idx].copy();bb=h[:,:,idx].copy();w=np.eye(2,3,dtype='f');mask=np.zeros(aa.shape,'uint8');mask[12:-12,12:-12]=1
    goal=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,20,.0003)
    try:con,w=cv2.findTransformECC(bb,aa,w,cv2.MOTION_AFFINE,goal,mask,5)
    except cv2.error:return None
    if con<.58:return None
    shift=(w[:,:2]@np.array([39.5,39.5])+w[:,2]-39.5)/40.
    size=np.diag(w[:,:2])-1.;off=abs(w[0,1])+abs(w[1,0]);delta=np.r_[shift,size]
    if max(abs(shift))>.24 or max(abs(size))>.36 or off>.39:return None
    q=cv2.warpAffine(a,w,(SIDE,SIDE),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)
    corr=distance(q[17:-17,17:-17],b[17:-17,17:-17]);halo=distance(q[8:-8,8:-8],b[8:-8,8:-8])
    return [*delta.tolist(),float(corr),float(halo),float(con),float(off),idx]


def proposals(im,rows,refs,bank):
    output=[];r=np.array(rows).reshape(-1,6)
    for row in r:
        c,x,y,w,h,s=row
        if s<.025 or c==10:output.append([]);continue
        a=chip(im,row);small=cv2.resize(a[16:-16,16:-16],(12,12),interpolation=cv2.INTER_AREA)
        choices=[]
        for n,score in refs:
            if score<.40:continue
            bb,templates=bank[n]
            for b,t in zip(bb[bb[:,0]==c],templates[bb[:,0]==c]):
                l=np.log(b[3:5]/row[3:5]);aspect=abs(l[0]-l[1]);sz=abs(l.mean())
                if aspect>.60 or sz>1.:continue
                q=distance(small,cv2.resize(t[16:-16,16:-16],(12,12),interpolation=cv2.INTER_AREA))
                if q>.25:choices.append((q+.18*score-.1*aspect-.04*sz,n,t,score))
        used=set();guesses=[]
        for _,n,t,sc in sorted(choices,key=lambda x:-x[0])[:7]:
            if n in used:continue
            warp=align(a,t)
            if warp is None:continue
            used.add(n);guesses.append([*warp,sc])
        output.append(guesses)
    return output


def run():
    _,tr,va=split();bank=library(sorted(tr));z=json.loads((D/'neighbors.json').read_text());assert z['sha']==sha(SPLIT)
    t=time.time()
    for tag in ['two400','three53']:
        src=BUILD/'fold0'/(tag+'.json');prior=json.loads(src.read_text());result={};names=sorted(prior)
        def one(n):
            im=np.load(CACHE/(n+'.npy'),mmap_mode='r');return proposals(im,prior[n],z['ids'][n],bank)
        with ThreadPoolExecutor(4) as w:
            for n,r in zip(names,w.map(one,names),strict=True):
                result[n]=r
                if len(result)%100==0:print(tag,len(result),round(time.time()-t,1),flush=True)
        dump(D/(tag+'-warps.json'),dict(source=sha(src),rows=result));print(tag,sum(bool(l) for v in result.values() for l in v),flush=True)

if __name__=='__main__':run()
