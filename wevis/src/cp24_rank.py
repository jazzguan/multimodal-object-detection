"""Scene-held-out quality estimation for WeVis #47. Train only on two-way rows."""
import os,sys
from pathlib import Path
from cp22_data import BUILD, WV, dump, sha
sys.path.insert(0,str(BUILD/'deps'))
os.environ.setdefault('OMP_NUM_THREADS','3')
import json
import numpy as np
from cp22_eval import context, measure, delta_metrics, reference, FOLD
from cp22_predict import read_predictions
from cp22_refiner import corners, center
from metrics import _match
from pool_metrics import bootstrap


def overlap(a,b):
    a,b=corners(a[:,1:5]),corners(b[:,1:5])
    inter=(np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2])).clip(0).prod(2)
    return inter/((a[:,2:]-a[:,:2]).prod(1)[:,None]+(b[:,2:]-b[:,:2]).prod(1)[None,:]-inter).clip(1e-12)


def snap(p,sizes):
    result={}
    for n,rows in p.items():
        a=np.array(rows,float).reshape(-1,6)
        wh=np.tile(sizes[n],2)
        boxes=center(np.round(corners(a[:,1:5])*wh)/wh)
        active=(boxes[:,2:]>0).all(1)
        a[active,1:5]=boxes[active]
        result[n]=a.tolist()
    return result


def collect(pred,sizes,leg,det,visual=None,gt=None):
    ids=[]; xs=[]; targets=[]
    for n in sorted(pred):
        b=np.array(pred[n],float).reshape(-1,6)
        if not len(b):continue
        ids.extend([n]*len(b))
        cls,x,y,w,h,s=b.T
        width,height=sizes[n]
        if np.any(np.diff(s)>0):raise ValueError('Expected descending scores')
        iou=overlap(b,b)
        np.fill_diagonal(iou,0)
        same=cls[:,None]==cls[None,:]
        higher=np.tri(len(b),k=-1,dtype=bool)
        neighbors=[(iou*select).max(1) for select in [same&higher,same&~higher,~same]]
        prev=(iou*(same&higher)*s[None,:]).max(1)
        cols=[s,np.log(s+1e-7),np.log(w*h),np.log(w/h),x,y,np.minimum.reduce([x-w/2,y-h/2,1-x-w/2,1-y-h/2]),
              np.full(len(s),float(width>700)),np.full(len(s),len(s)),np.arange(len(s)),*neighbors,prev]
        first=len(cols)
        for view in [leg,det]:
            r=np.array(view[n],float).reshape(-1,6)
            z=overlap(b,r)*(cls[:,None]==r[None,:,0])
            cols.extend([z.max(1,initial=0),(z*r[None,:,5]).max(1,initial=0),((z>=.5)*r[None,:,5]).max(1,initial=0)])
        middle=len(cols)
        if visual:
            d=np.array(visual['refiner'][n]); v=np.array(visual['verifier'][n]); a=np.abs(d[:,:4]); dev=d[:,4:8]
            cols.extend([v[:,0],v[:,1],v[:,2],d[:,8],a.mean(1),a.max(1),dev.mean(1),dev.max(1)])
        xs.append(np.column_stack([*cols,np.eye(12)[cls.astype(int)]]))
        if gt is not None:
            q=np.zeros(len(b))
            for c in np.unique(cls):
                q[cls==c]=_match(b[cls==c],gt[n][gt[n][:,0]==c]).mean(1)
            targets.extend(q)
    X=np.vstack(xs)
    return dict(names=np.array(ids),X=X,y=np.asarray(targets),first=first,middle=middle)


def matrix(b,mode):
    X=b['X']; left=b['first']; mid=b['middle']
    return {'geom':np.c_[X[:,:left],X[:,-12:]],'support':np.c_[X[:,:mid],X[:,-12:]],
            'image':np.c_[X[:,:left],X[:,mid:]],'all':X}[mode]


def update(p,q,amount=.65):
    out={}; i=0
    for n in sorted(p):
        rows=[]
        for r in p[n]:
            val=(1-amount)*r[5]+amount*float(q[i]); i+=1
            rows.append([*r[:5],min(1,max(1e-6,val))])
        out[n]=sorted(rows,key=lambda r:-r[5])
    assert len(q)==i
    return out


class RidgeRank:
    def design(self,x):
        a=x[:,1:4]
        bumps=np.maximum(a[:,:,None]-self.knots,0.).reshape(len(x),-1)
        return np.column_stack([x,bumps,x[:,0:1]*x[:,2:],x[:,0]**.5,x[:,0]**2])

    def __init__(self,x,y):
        self.knots=np.percentile(x[:,1:4],[10,30,50,70,90],axis=0).T[None]
        a=self.design(x); self.mu=a.mean(0); self.std=a.std(0).clip(.015)
        z=(a-self.mu)/self.std
        self.mean=y.mean(); self.coef=np.linalg.solve(z.T@z+np.eye(z.shape[1])*200,z.T@(y-self.mean))

    def predict(self,x):return (self.design(x)-self.mu)/self.std@self.coef+self.mean


def fit(x,y,seed):
    if '--ridge' in sys.argv:return RidgeRank(x,y)
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(max_iter=65,learning_rate=.07,max_leaf_nodes=7,min_samples_leaf=40,
                                         l2_regularization=2.,early_stopping=False,random_state=seed).fit(x,y)


def crossfit(train,test,mode,ctx):
    _,_,scenes,folds=ctx
    x=matrix(train,mode); z=matrix(test,mode)
    y=train['y']; names=train['names']; out=np.full(len(y),np.nan)
    for f,ids in enumerate(folds):
        valid=np.isin(names,ids)
        if {scenes[n] for n in names[~valid]} & {scenes[n] for n in ids}:raise ValueError('overlap')
        m=fit(x[~valid],y[~valid],21+f)
        out[valid]=m.predict(x[valid])
    assert np.isfinite(out).all()
    held={scenes[n] for n in test['names']}
    use=np.array([scenes[n] not in held for n in names])
    zhat=fit(x[use],y[use],21).predict(z)
    return np.clip(out,0,1),np.clip(zhat,0,1)


def main():
    if '--ridge' in sys.argv:
        from contextlib import nullcontext
        threadpool_limits=lambda **kw:nullcontext()
    else:
        from threadpoolctl import threadpool_limits
    ctx=context()
    save=BUILD/('cp24-ridge' if '--ridge' in sys.argv else 'cp24-rank')
    save.mkdir(parents=True,exist_ok=True)
    names=['two400','three53']
    p=[read_predictions(BUILD/'fold0'/(tag+'.json')) for tag in names]
    base=[reference(r,tag,ctx) for tag,r in zip(names,p)]
    leg=read_predictions(FOLD/'vlm_cp21b_cp9_val400.json')
    det=read_predictions(FOLD/'cp18a_val400_xc.json')
    audit=json.loads((BUILD/'cp23-fold0/report.json').read_text())
    features=[]
    for tag,r in zip(names,p):
        assert audit['groups'][tag]['sha256']==sha(BUILD/'fold0'/(tag+'.json'))
        visual=json.loads((BUILD/'cp23-fold0'/(tag+'-evidence.json')).read_text())
        features.append(collect(r,ctx[1],leg,det,visual,ctx[0] if tag=='two400' else None))
    report={'base':base,'tests':{}}
    def assess(key,pairs):
        rec=report['tests'][key]={}
        for i,(tag,boxes) in enumerate(zip(names,pairs)):
            stats=measure(boxes,ctx)
            d=delta_metrics(stats,base[i])
            print(key,tag,'mAP %.6f'%stats['map50_95'],'delta',*(f'{d[k]:+.5f}' for k in ['map50_95','map75','small_ap75','noTri','gt_weighted']),
                  'folds',','.join(f'{v:+.4f}' for v in d['folds']),flush=True)
            rec[tag]=dict(metrics=stats,delta=d)
            dump(save/(key+'-'+tag+'.json'),boxes)
        dump(save/'report.json',report)
    assess('pixel',[snap(src,ctx[1]) for src in p])
    with threadpool_limits(limits=2):
        for mode in ['geom','support','image','all']:
            scores=crossfit(*features,mode,ctx)
            for amount in [.65,.95,.35]:
                assess(mode+'-'+str(round(amount*100)),[update(r,q,amount) for r,q in zip(p,scores)])
    print('DONE',flush=True)


if __name__=='__main__':main()
