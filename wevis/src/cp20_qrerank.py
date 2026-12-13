"""CPU-only nested residual ranking on immutable CP21b traces."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import pickle
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor
from cp20_cp21b import context, BASE, read_json
from cp20_relstd_cross import overlap
from metrics import _match, _average_precision, _corners

OUT=Path('runs/cp20-qrerank')
LAM=(.25,.5,1.,2.,3.,4.)
MODELS={'M1':(10,100,1000),'M2':(0,),'M3':(10,100,1000)}
COMMON='log_base vlm support reverse pair edge center aspect_mad log_area log_w log_h aspect low crowd ratio'.split()
CROSS='det has_v has_d both iou cross_center area_ratio'.split()


def features(r,item,rows,low):
    v,d,ms,k,_=item
    c,x,y,w,h,s=r
    edge=center=aspect=0.
    if len(ms)>1:
        a=np.array(list(ms.values()))
        def mad(x):
            return np.median(abs(x-np.median(x,axis=0)),axis=0)
        edge=float(np.sum(mad(_corners(a))/(np.array([w,h,w,h])+1e-4)))
        center=float(np.linalg.norm(mad(a[:,1:3])/[w,h]))
        aspect=mad(np.log(a[:,3]/a[:,4]))
    near=[q[5] for q in rows if q[0]==c and .15<=overlap(r,q)<.7]
    both=bool(v and d)
    prefix='b_' if any('b_'+key in ms for key in ('reverse','highres','mirror')) else ''
    pair=all(prefix+key in ms for key in ('highres','mirror'))
    return [np.log(s+1e-6),v[5] if v else 0,len(ms)/k,'b_reverse' in ms,pair,
            edge,center,aspect,np.log(w*h),np.log(w),np.log(h),w/h,low,len(near),
            s/(s+max(near)) if near else 1.,d[5] if d else 0,bool(v),bool(d),both,
            overlap(v,d) if both else 0,np.hypot((v[1]-d[1])/w,(v[2]-d[2])/h) if both else 0,
            np.log(v[3]*v[4]/(d[3]*d[4])) if both else 0]


class Data:
    def __init__(self,tag,gt=None):
        with (OUT/(tag+'.pkl')).open('rb') as f:
            self.p,self.meta,sizes=pickle.load(f)
        self.names=sorted(self.p)
        self.cols=COMMON if tag in ('44','46') else COMMON+CROSS
        self.slices={}
        feat=[]
        self.events=[]
        for n in self.names:
            rr=self.p[n]
            start=len(feat)
            feat.extend(features(r,item,rr,sizes[n][0]<=700) for r,item in zip(rr,self.meta[n],strict=True))
            self.slices[n]=slice(start,len(feat))
            if gt is None:
                continue
            a=np.array(rr).reshape(-1,6)
            for c in np.union1d(a[:,0],gt[n][:,0]).astype(int):
                idx=np.flatnonzero(a[:,0]==c)
                rows=a[idx]
                truth=gt[n][gt[n][:,0]==c]
                self.events.append((n,c,idx+start,rows,truth,_match(rows,truth)))
        self.x=np.array(feat,float)[:,:len(self.cols)]
        self.s=np.array([r[5] for n in self.names for r in self.p[n]])
        self.y=np.zeros(len(self.s))
        for _,_,idx,_,_,hit in self.events:
            self.y[idx]=hit.mean(axis=1)
        assert np.isfinite(self.x).all() and self.rows(self.s)==self.p

    def rows(self,s):
        return {n:sorted([r[:5]+[float(t)] for r,t in zip(self.p[n],s[self.slices[n]],strict=True)],
                         key=lambda r:-r[5]) for n in self.names}

    def score(self,d,lam):
        # A single fixed global scale keeps confidences in (0,1] without changing rank.
        return np.exp(self.x[:,0]+lam*np.clip(d,-.5,.5)-lam*.5-1e-6) if lam else self.s

    def evaluator(self,names):
        count=np.zeros(12,int)
        hits=np.zeros((len(self.s),10),bool)
        classes=[[] for _ in count]
        ambiguous=[]
        for n,c,idx,rows,truth,h in self.events:
            if n in names:
                count[c]+=len(truth)
                classes[c].extend(idx)
                hits[idx]=h
                if len(idx)>1 and h.any():
                    ambiguous.append((idx,rows,truth))
        active=[(np.asarray(classes[c],int),count[c]) for c in np.flatnonzero(count)]
        def evaluate(s):
            current=hits.copy()
            for idx,rows,truth in ambiguous:
                scores=s[idx]
                if (scores[1:]>scores[:-1]).any():
                    order=np.argsort(-scores,kind='stable')
                    current[idx[order]]=_match(rows[order],truth)
            return float(np.mean([_average_precision(current[i[np.argsort(-s[i],kind='stable')]],k)
                                  for i,k in active]))
        return evaluate


def fit(data,train,other,valid,model,alpha,importance=False):
    cols=data.cols
    if model=='M3':
        cols=['edge','iou','both','ratio','log_area'] if 'iou' in cols else ['edge','support','center','ratio','log_area']
    sel=[data.cols.index(c) for c in cols]
    t=data.x[train]
    y=data.y[train]
    residual=y-IsotonicRegression().fit_transform(t[:,0],y)
    scale=StandardScaler()
    x=scale.fit_transform(t[:,sel])
    estimator=HistGradientBoostingRegressor(max_depth=2,min_samples_leaf=40,max_iter=80,
              l2_regularization=10.,early_stopping=False,random_state=20) if model=='M2' else Ridge(alpha=alpha)
    estimator.fit(x,residual)
    z=scale.transform(other.x[valid][:,sel])
    output=estimator.predict(z)
    weights={}
    if importance:
        if model=='M2':
            rng=np.random.default_rng(20)
            for j,c in enumerate(cols):
                changed=x.copy()
                rng.shuffle(changed[:,j])
                weights[c]=float(np.mean((estimator.predict(changed)-residual)**2)-np.mean((estimator.predict(x)-residual)**2))
        else:
            weights=dict(zip(cols,estimator.coef_.tolist()))
    return output,weights


def run(tag):
    folds,scenes,sizes,gt,clean=context()
    data=Data(tag,gt)
    f=np.array([folds[n] for n in data.names for _ in data.p[n]])
    allowed=np.array([n in clean for n in data.names for _ in data.p[n]])
    result={'choices':{},'importance':{},'grid':{}}
    preds={m:np.zeros(len(f)) for m in MODELS}
    cache={}
    for outer in [0,1,2,3,4,'lock']+(['clean'] if tag=='400' else []):
        ids={n for n in data.names if folds[n]!=outer and (outer!='clean' or n in clean)}
        train=allowed if outer=='clean' else f!=outer if isinstance(outer,int) else np.ones(len(f),bool)
        evaluate=data.evaluator(ids)
        grid={}
        for model,alphas in MODELS.items():
            values=[]
            for alpha in alphas:
                d=np.zeros(len(f))
                for g in range(5):
                    if g==outer:
                        continue
                    inner=train & (f!=g)
                    valid=train & (f==g)
                    key=(model,alpha,inner.tobytes())
                    if key not in cache:
                        cache[key]=fit(data,inner,data,~inner,model,alpha)[0]
                    d[valid]=cache[key][valid[~inner]]
                values.extend((evaluate(data.score(d,l)),alpha,l) for l in LAM)
            best=max(values,key=lambda t:t[0])
            grid[model]=values
            _,alpha,lam=best
            result['choices'].setdefault(str(outer),{})[model]=best
            if isinstance(outer,int):
                d=fit(data,train,data,~train,model,alpha)[0]
                delta=np.zeros(len(f))
                delta[~train]=d
                preds[model][~train]=data.score(delta,lam)[~train]*np.exp((lam-4)*.5)
            else:
                _,imp=fit(data,train,data,train,model,alpha,True)
                result['importance'].setdefault(outer,{})[model]=imp
        result['grid'][str(outer)]=grid
        print(tag,outer,result['choices'][str(outer)],flush=True)
    if tag=='400':
        assert len(clean)==277
        assert not {scenes[n] for n in clean}&{scenes[n] for n in read_json(BASE/'ablation-doubleblind.json')['stems']['all_double_blind']}
    (OUT/(tag+'-lock.json')).write_text(json.dumps(result,indent=2))
    with (OUT/(tag+'-oof.pkl')).open('wb') as fp:
        pickle.dump({m:data.rows(s) for m,s in preds.items()},fp)


if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(run,['400','46','44']))
