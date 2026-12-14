"""Local geometric feature memory, trained only with the provided images."""
from cp22_data import BUILD,CACHE,split,SPLIT,dump,sha,labels
import numpy as np,cv2,json,time
from concurrent.futures import ThreadPoolExecutor

D=BUILD/'cp43';SRC=BUILD/'cp41/neighbors.json'


def extract(x):
    gray=cv2.cvtColor(x[:,:,:3],cv2.COLOR_RGB2GRAY);gray=cv2.resize(gray,(960,540),interpolation=cv2.INTER_AREA)
    sift=cv2.SIFT_create(nfeatures=1500,contrastThreshold=.021)
    k,d=sift.detectAndCompute(gray,None)
    if d is None:return np.zeros((0,2),'f'),np.empty((0,128),'f')
    pts=(np.array([p.pt for p in k],dtype='f')+.5)/[960,540]
    return pts.astype('f'),np.sqrt(d/d.sum(1,keepdims=True).clip(1.))


def cache(n):
    loc=D/'train'/(n+'.npz')
    if loc.is_file():return
    p,d=extract(np.load(CACHE/(n+'.npy'),mmap_mode='r'))
    np.savez(loc,p=p,d=np.rint(d*512).clip(0,255).astype('uint8'))


def run():
    (D/'train').mkdir(exist_ok=True,parents=True);t=time.time();m,_,_=split()
    with ThreadPoolExecutor(5) as pool:
        for j,_ in enumerate(pool.map(cache,sorted(m)),1):
            if j%400==0:print(j,round(time.time()-t,1),flush=True)

if __name__=='__main__':run()
