"""Retrieve reference pictures by RGB/thermal/depth features from the frozen vision model."""
import numpy as np,torch,time,json
from concurrent.futures import ThreadPoolExecutor
from cp22_data import CACHE,BUILD,split,dump,SPLIT,sha

D=BUILD/'cp41';C=BUILD/'cp32-color-1280-512'


def describe(p):
    d=torch.load(p,map_location='cpu',weights_only=True,mmap=True)
    chunks=d['visual'].split((d['grid'].prod(1)//4).tolist(),dim=1)
    vectors=[]
    for x in chunks:
        a=x.float();v=torch.nn.functional.normalize(a,dim=-1).mean(1)
        vectors.append(v)
    return torch.stack(vectors).numpy()


def cache(names,mode):
    torch.set_num_threads(1);t0=time.time();folder=C/mode/'normal';D.mkdir(exist_ok=True,parents=True);data=[]
    with ThreadPoolExecutor(3) as w:
        for v in w.map(describe,(folder/(n+'.pt') for n in names)):
            data.append(v)
            if len(data)%500==0:print('embedded',len(data),round(time.time()-t0,2),flush=True)
    np.savez(D/(mode+'.npz'),names=names,v=np.array(data))


def index(names,v,tr,query,k=12):
    idx={n:i for i,n in enumerate(names)};fit=np.array([idx[n] for n in tr]);valid=np.array([idx[n] for n in query])
    assert not set(tr)&set(query)
    x=v-v[fit].mean(0);x/=np.linalg.norm(x,axis=-1,keepdims=True).clip(1.e-6)
    weight=np.sqrt(np.outer([.69,.21,.10],[.18,.15,.32,.35])).astype('f')
    x=(x*weight[None,:,:,None]).reshape(len(v),-1);sim=x[valid]@x[fit].T
    return {n:[[tr[i],float(q[i])] for i in np.argsort(-q,kind='stable')[:k]] for n,q in zip(query,sim,strict=True)}


def train_index():
    m,t,v=split();names=sorted(m);t=sorted(t);v=sorted(v)
    path=D/'train.npz'
    if not path.is_file():cache(names,'train')
    a=np.load(path);assert a['names'].tolist()==names
    idx=index(names,a['v'],t,v);dump(D/'neighbors.json',dict(sha=sha(SPLIT),ids=idx))
    print('neighbors',np.round(np.percentile([l[0][1] for l in idx.values()],[0,5,25,50,75,90,100]),3),flush=True)

if __name__=='__main__':train_index()
