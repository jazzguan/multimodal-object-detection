"""CP27: estimate each side's residual with scene-group out-of-fold fits.

Source cues, crop estimates and neighborhood information are independent of
annotations; labels only enter learn() via targets(). Positive means outward.
"""
import os,sys
from pathlib import Path
import numpy as np
import json
from cp24_rank import (BUILD,FOLD,read_predictions,overlap,center,corners,context,
                       delta_metrics,measure,dump,sha)
from cp25_scale_eval import offsets,inputs
from cp25_geometry import average
from threadpoolctl import threadpool_limits
from sklearn.ensemble import HistGradientBoostingRegressor
from cp24_interval import paired

SIGN=np.array([-1.,-1.,1.,1.])
FLIP=[2,3,0,1]
TAGS=('two400','three53')


def source_evidence(b,edges,wh,v):
    """Choose a supporting source by IoU and confidence, independent of the GT."""
    v=np.array(v,float).reshape(-1,6)
    if not len(v):return np.zeros_like(wh),np.zeros(len(b)),np.zeros(len(b))
    ov=overlap(b,v)*(b[:,0:1]==v[None,:,0])
    idx=np.argmax(ov*np.power(.05+v[None,:,5],.25),axis=1)
    q=ov[np.arange(len(b)),idx]; picked=v[idx]
    shift=(corners(picked[:,1:5])-edges)/wh*SIGN
    valid=q>=.36
    return np.where(valid[:,None],shift.clip(-.3,.3),0.),np.where(valid,picked[:,5],0.),q


def targets(b,edges,wh,gt):
    if len(gt)==0:return np.zeros_like(wh),np.zeros(len(b))
    ov=overlap(b,gt)*(b[:,0:1]==gt[None,:,0]);idx=ov.argmax(1);q=ov.max(1)
    t=(corners(gt[idx,1:5])-edges)/wh*SIGN
    # A group of 10 overlapping low-confidence proposals should not dominate one GT.
    vote=(q>=.46)*np.minimum(1.,b[:,5]*12.)**.65 *(.4+.6*np.clip((q-.48)/.25,0,1))
    denom=np.bincount(idx,weights=vote,minlength=len(gt))
    return t,vote/np.maximum(denom[idx],1.)**.70


def design(pred,sizes,vlm,cp,bank,gt=None):
    blocks=[];names=[];ts=[];weights=[];prior=[]
    for n in sorted(pred):
        b=np.array(pred[n],float).reshape(-1,6)
        if not len(b):continue
        e=corners(b[:,1:5]);wh=np.tile(b[:,3:5],(1,2))
        pixels=wh*np.tile(sizes[n],2)
        c,x,y,w,h,s=b.T
        cols=[]
        def add(*seq):
            for v in seq:
                v=np.asarray(v,dtype=np.float32)
                cols.append(np.broadcast_to(v[:,None] if v.ndim==1 and len(v)==len(b) else v,wh.shape))
        def describe(delta):
            add(delta,delta[:,FLIP],abs(delta),delta+delta[:,FLIP],abs(delta).mean(1),abs(delta).max(1))
        rim=(e-np.array([0,0,1,1]))*(-SIGN)/wh
        add(np.log(pixels),np.log(wh),np.log(w*h),np.log(w/h),np.log(s+1e-8),rim.clip(0,2),
            np.tile([0.,1.,0.,2.],(len(b),1)),float(sizes[n][0]>700),np.arange(len(b)),len(b))
        for i in range(12):add(c==i)
        nbr=overlap(b,b)*(c[:,None]==c[None,:]);np.fill_diagonal(nbr,0)
        stronger=nbr*(s[None,:]>=s[:,None]);add(nbr.max(1),stronger.max(1),(nbr*s[None,:]).max(1))
        a,sa,oa=source_evidence(b,e,wh,vlm[n]);d,sd,od=source_evidence(b,e,wh,cp[n]);add(sa,oa,sd,od)
        describe(a);describe(d);add(a-d,abs(a-d))
        ref=np.array(bank[0][n])[:,:4]*SIGN
        for model in bank:
            est=np.array(model[n]);delta=est[:,:4]*SIGN;unc=est[:,4:8]
            describe(delta);add(unc,unc.mean(1),est[:,8],delta/(.015+unc),delta-d,delta-a,abs(delta-d),abs(delta-a),delta-ref)
        blocks.append(np.stack(cols,axis=-1).reshape(-1,len(cols)))
        prior.append(ref*.5);names.extend([n]*len(b))
        if gt is not None:
            t,weight=targets(b,e,wh,gt[n]);ts.append(t);weights.append(weight)
    return dict(X=np.vstack(blocks),names=np.array(names),prior=np.vstack(prior),
                y=np.vstack(ts) if ts else None,w=np.concatenate(weights) if weights else None)


def learn(train,rows,method):
    mask=np.repeat(rows&(train['w']>0),4);X=train['X'][mask]
    residual=method.startswith('res');loss='absolute_error' if 'mae' in method else 'squared_error'
    target=train['y']-train['prior'] if residual else train['y']
    y=target.ravel()[mask].clip(-.16,.16)
    weight=np.repeat(train['w'],4)[mask]
    model=HistGradientBoostingRegressor(max_iter=85,learning_rate=.071,max_leaf_nodes=8,
        min_samples_leaf=55,loss=loss,l2_regularization=3.,max_bins=96,early_stopping=False,random_state=275)
    model.fit(X,y,sample_weight=weight/weight.mean())
    return model


def predict(model,z,rows,method):
    out=model.predict(z['X'][np.repeat(rows,4)]).reshape(-1,4)
    if method.startswith('res'):out+=z['prior'][rows]
    return out.clip(-.20,.20)


def crossfit(train,test,ctx,method):
    scenes,folds=ctx[2:];names=train['names'];out=np.full_like(train['prior'],np.nan)
    for fold in folds:
        check=np.isin(names,fold)
        assert not ({scenes[n] for n in names[~check]}&{scenes[n] for n in fold})
        model=learn(train,~check,method);out[check]=predict(model,train,check,method)
    assert np.isfinite(out).all()
    excluded={scenes[n] for n in test['names']}
    model=learn(train,np.array([scenes[n] not in excluded for n in names]),method)
    return out,predict(model,test,np.ones(len(test['names']),bool),method)


def apply(r,offsets,q,quality=1.):
    i=0;result={}
    for n in sorted(r):
        if not len(r[n]):result[n]=[];continue
        b=np.asarray(r[n],float).copy();nxt=i+len(b)
        wh=np.tile(b[:,3:5],(1,2));e=corners(b[:,1:5]);xy=(e+offsets[i:nxt]*SIGN*wh).clip(0,1)
        valid=(xy[:,2:]>xy[:,:2]).all(1)
        b[valid,1:5]=center(xy[valid]);i=nxt
        if quality:b[:,5]=np.clip(b[:,5]*np.exp(quality*(np.array(q[n])[:,8]-1)),1e-6,1.)
        result[n]=sorted(b.tolist(),key=lambda x:-x[5])
    assert i==len(offsets)
    return result


def validate(models,folder,methods):
    ctx=context();root=BUILD/folder;root.mkdir(exist_ok=True)
    a=read_predictions(FOLD/'vlm_cp21b_cp9_val400.json');b=read_predictions(FOLD/'cp18a_val400_xc.json')
    dataset=[];info=[];report={}
    for tag in TAGS:
        p,r,control=inputs(ctx,tag);bank=[offsets(k,tag) for k in models]
        data=design(p,ctx[1],a,b,bank,ctx[0] if tag=='two400' else None)
        print(tag,'design',data['X'].shape,flush=True)
        dataset.append(data);info.append((p,r,control,bank[0]))
    with threadpool_limits(limits=3):
        for method in methods:
            estimates=crossfit(*dataset,ctx,method)
            for mix in [1.,.5]:
                key=method+'-'+str(mix);report[key]={}
                for tag,off,data,(p,r,control,q) in zip(TAGS,estimates,dataset,info):
                    shift=off*mix+(1.-mix)*data['prior']
                    pred=apply(r,shift,q);m=measure(pred,ctx);d=delta_metrics(m,control)
                    print(key,tag,'%.6f'%m['map50_95'],*(f'{d[t]:+.5f}' for t in ('map50_95','map75','small_ap75','noTri','gt_weighted')),np.round(d['folds'],4),flush=True)
                    report[key][tag]=dict(metrics=m,delta=d)
                    dump(root/(key+'-'+tag+'.json'),pred)
                    if mix==1.:np.save(root/(method+'-'+tag+'.npy'),off,allow_pickle=False)
                dump(root/'report.json',report)
    print('DONE',flush=True)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--models',nargs='+',default=['12','16','8'])
    parser.add_argument('--methods',nargs='+',default=['mse','mae','res_mse','res_mae'])
    parser.add_argument('--name',default='cp27-sides')
    args=parser.parse_args();validate(args.models,args.name,args.methods)
