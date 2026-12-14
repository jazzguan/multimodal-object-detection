"""Class-conditional matched hard negatives from Train2000, visual verification only."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='4'
import numpy as np, time
from cp45_panels import truth,read,BUILD,dump,arr
from cp22_data import sha,SPLIT,split
from pool_metrics import map_on
D=BUILD/'cp60';BANK=BUILD/'cp49'


def unit(x):return x/np.maximum(1.e-7,np.linalg.norm(x,axis=-1,keepdims=True))


def fit_negative(candidates,targets):
    # Centre to train average. Keep per-layer and sensor scales equal.
    weights=np.sqrt(np.array([.26,.18,.11,.03,.10,.06,.04,.015,.065,.045,.065,.035],dtype='f')[:,None])
    def norm(x):return (unit(x.astype('f')-mu)*weights).reshape(len(x),-1)
    mu=candidates.astype('f').mean(0);x=norm(candidates)
    y=targets[:,0].astype('f');hard=targets[:,1];aug=targets[:,2]
    weight=np.where(y>0,np.where(aug>0,.6,1.),np.clip((hard/.22)**.45,.35,2.))
    weight*=np.where(y>.5,len(y)/(2*y.sum()),len(y)/(2*(1-y).sum()));weight=weight.clip(.10,5.)
    # Kernel logistic model: a real hard negative should influence visually related queries.
    def kernel(a,b):
        sim=np.clip(a@b.T,-1,1).astype(float)
        return .65*sim+.2*sim**2+.15*np.exp(5*(sim-1.))
    k=kernel(x,x);coef=np.zeros(len(y));bias=np.zeros(len(y))
    for _ in range(6):
        z=k@coef+bias;p=1/(1+np.exp(-z.clip(-18,18)));w=weight*p*(1-p)
        target=z-bias+(y-p)/(p*(1-p)).clip(.0001)
        coef=np.linalg.solve(k+np.diag(1.25/w.clip(.0001)),target)
    def verify(q):
        out=[]
        for start in range(0,len(q),160):
            z=norm(q[start:start+160]);sim=z@x.T
            best=[]
            for choice in (y>0,y<1):
                h=sim[:,choice];kk=min(4,h.shape[1]);nearest=np.partition(h,-kk,axis=1)[:,-kk:]
                best.append(.6*nearest.max(1)+.4*nearest.mean(1))
            out.append(np.column_stack([kernel(z,x)@coef,*best]))
        return np.vstack(out) if out else np.empty((0,3))
    return verify


def build():
    D.mkdir(exist_ok=True);a=np.load(BANK/'fit-bank.npz',allow_pickle=False);x=a['x'];r=a['rows'];y=a['target'];ids=np.repeat(a['names'],a['counts'])
    assert set(ids)==set(split()[1]) and len(x)==len(r)==len(y)
    allq={};t0=time.time();rng=np.random.default_rng(6017)
    for tag in ('two400','three53'):
        z=np.load(BANK/(tag+'-bank.npz'),allow_pickle=False);q=z['rows'];p=read(BUILD/'fold0'/f'{tag}.json');assert set(z['names'])==set(p)
        assert np.array_equal(q,np.array([v for n in sorted(p) for v in p[n]]));allq[tag]=(z['x'],q,np.full((len(q),3),np.nan))
    for c in range(12):
        active=r[:,0]==c;chosen=[]
        for mask,cap in ((active&(y[:,1]>=.55)&(y[:,3]==0),390),(active&(y[:,1]>=.65)&(y[:,3]==1),260),(active&(y[:,1]<.15)&(y[:,3]==0),650)):
            idx=np.flatnonzero(mask);prob=r[idx,5]**.45
            chosen.extend(rng.choice(idx,min(len(idx),cap),replace=False,p=prob/prob.sum()) if len(idx) else [])
        ii=np.array(chosen);t=np.c_[y[ii,1]>=.55,r[ii,5],y[ii,3]]
        assert t[:,0].sum()>0 and t[:,0].mean()<1
        func=fit_negative(x[ii],t)
        for tag,(v,q,score) in allq.items():
            take=q[:,0]==c;score[take]=func(v[take])
        print(c,len(ii),round(time.time()-t0,1),flush=True)
    for tag,(v,q,score) in allq.items():
        assert np.isfinite(score).all();np.savez(D/(tag+'.npz'),values=score,rows=q,source=sha(__file__),split=sha(SPLIT))

if __name__=='__main__':build()
