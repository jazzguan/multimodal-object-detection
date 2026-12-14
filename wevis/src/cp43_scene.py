"""Visual place recognition, local alignment and template confirmation for static objects."""
from functools import lru_cache
from cp43_keypoints import D,SRC,split,SPLIT,sha,labels,CACHE,cv2,json,time,ThreadPoolExecutor,np,dump
from cp41_match import chip,align,distance


@lru_cache(550)
def features(n):
    with np.load(D/'train'/(n+'.npz')) as z:return z['p'],z['d'].astype('f')


def match(a,b):
    pa,da=a;pb,db=b
    if min(len(pa),len(pb))<16:return
    matcher=cv2.BFMatcher(cv2.NORM_L2);pairs=matcher.knnMatch(da,db,k=2)
    good=[(i.queryIdx,i.trainIdx) for i,j in pairs if i.distance<j.distance*.775]
    if len(good)<12:return
    u,v=np.asarray(good).T;p,q=pa[u],pb[v]
    mat,ok=cv2.findHomography(p,q,cv2.RANSAC,.005,maxIters=1000,confidence=.995)
    if mat is None or not np.isfinite(mat).all() or ok.sum()<12:return
    ok=ok[:,0].astype(bool);p=p[ok];q=q[ok]
    if len(np.unique(q,axis=0))<10:return
    mid=np.array([[[.5,.5],[.51,.5],[.5,.51]]],np.float32);r=cv2.perspectiveTransform(mid,mat)[0]
    jac=(r[1:]-r[:1])*100
    if np.linalg.det(jac)<.15 or np.linalg.det(jac)>6 or np.max(abs(jac))>3 or min(np.diag(jac))<.3:return
    return mat,p,q


def locate(ref,query,g,m):
    mat,p,q=m;found=[]
    for row in g:
        c,x,y,w,h=row
        if c in (0,2,10) or min(w,h)<.002:continue
        # Local inliers constrain perspective and parallax near this object.
        dist=np.linalg.norm(np.maximum(np.abs(p-[x,y])-[w*.5,h*.5],0.),axis=1)
        if np.sum(dist<.15)<3:continue
        sel=np.argsort(dist)[:48];uv=p[sel];xy=q[sel]
        reg,inl=cv2.estimateAffinePartial2D(uv,xy,method=cv2.RANSAC,ransacReprojThreshold=.003,maxIters=200)
        rect=np.array([[x-w/2,y-h/2],[x+w/2,y-h/2],[x-w/2,y+h/2],[x+w/2,y+h/2]],'f')
        warped=cv2.perspectiveTransform(rect[None],mat)[0]
        if reg is not None and inl.sum()>=6:
            guess=rect@reg[:,:2].T+reg[:,2]
            diff=abs(warped-guess).mean(0)
            if max(diff/[w,h])<.45:warped=.35*warped+.65*guess
        wh=warped.max(0)-warped.min(0);center=warped.mean(0)
        if min(wh)<.003 or min(center)<0 or max(center)>1 or np.max(abs(np.log(wh/[w,h])))>1.1:continue
        box=np.r_[c,center,wh];a=chip(query,box);b=chip(ref,row)
        initial=distance(a[15:-15,15:-15],b[15:-15,15:-15]);transform=align(a,b)
        if transform is None:continue
        z=np.array(transform);new=box.copy();new[1:]+=z[:4]*np.tile(wh,2)
        if min(new[3:])<.002 or min(new[1:3])<0. or max(new[1:3])>1.:continue
        found.append(dict(b=box.tolist(),aligned=new.tolist(),e=transform,raw=initial,local=int((dist<.065).sum()),total=len(p)))
    return found


def infer(q,feat,refs,load):
    ret=[]
    for n,sim in refs:
        if sim<.58:continue
        m=match(features(n),feat)
        if m is None:continue
        ref,g=load(n);found=locate(ref,q,g,m)
        for item in found:item['sim']=sim
        if found:ret.append(found)
    return ret


def val():
    t=time.time();idx=json.loads(SRC.read_text());assert idx['sha']==sha(SPLIT);tr=set(split()[1]);names=sorted(idx['ids'])
    def fetch(n):
        assert n in tr
        return np.load(CACHE/(n+'.npy'),mmap_mode='r'),np.unique(labels(n),axis=0)
    def one(n):
        q=np.load(CACHE/(n+'.npy'),mmap_mode='r');return infer(q,features(n),idx['ids'][n],fetch)
    result={}
    with ThreadPoolExecutor(4) as pool:
        for n,obs in zip(names,pool.map(one,names),strict=True):
            result[n]=obs
            if len(result)%80==0:
                print(len(result),sum(map(bool,result.values())),sum(len(r) for v in result.values() for r in v),round(time.time()-t,1),flush=True)
                dump(D/'val.json',result)

if __name__=='__main__':val()
