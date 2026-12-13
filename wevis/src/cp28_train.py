"""Scene OOF semantic and ranking model on real proposals, including false positives."""
from pathlib import Path
import argparse,sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from cp24_rank import (BUILD,FOLD,dump,sha,context,collect,read_predictions,overlap,update,
                       measure,delta_metrics)
from cp25_scale_eval import inputs,offsets
from cp28_embeddings import OUT,load_group,PRETRAINED_SHA
from package_cp24 import load_json
from cp25_joint import transfer


def load(tag,src,p,ctx,vlm,det,side=192):
    ar=np.load(OUT/f'{tag}-{side}.npz',allow_pickle=False)
    if str(ar['inputs'])!=sha(src) or str(ar['encoder'])!=PRETRAINED_SHA:raise ValueError(tag)
    assert ar['names'].tolist()==sorted(p) and ar['counts'].tolist()==[len(p[n]) for n in sorted(p)]
    visual=load_json(BUILD/'cp23-fold0'/(tag+'-evidence.json')) if tag!='test' else load_json(BUILD/'CP24-R65-56938/test-evidence.json')
    d=collect(p,ctx[1],vlm,det,visual,ctx[0] if tag=='two400' else None)
    edge=offsets('12',tag) if tag!='test' else load_json(BUILD/'cp25-e12/official-evidence.json')['outputs']
    aux=np.array([z for n in sorted(p) for z in edge[n]],float)
    # No class order encoded as a continuous value. Proposal identity is independent of updated ranks.
    d['X']=np.column_stack((d['X'],aux[:,8],np.abs(aux[:,:4]).mean(1),aux[:,4:8].mean(1),np.max(aux[:,4:8],1)))
    d['visual']=ar['x'].astype(np.float32)
    d['label']=np.array([int(r[0]) for n in sorted(p) for r in p[n]],int)
    if tag=='two400':
        targets=[]
        for n in sorted(p):
            b=np.array(p[n],float).reshape(-1,6);g=ctx[0][n]
            if not len(g):targets.extend([[12,0,0]]*len(b));continue
            ol=overlap(b,g);q=ol.max(1);cl=g[ol.argmax(1),0]
            correct=(ol*(b[:,0:1]==g[None,:,0])).max(1)
            targets.extend(np.c_[np.where(q>=.44,cl,12),q,correct])
        d['target']=np.asarray(targets)
    return d


class Model(nn.Module):
    def __init__(self,k):
        super().__init__()
        self.img=nn.Sequential(nn.Dropout(.24),nn.Linear(9*384,128),nn.LayerNorm(128),nn.SiLU(),nn.Dropout(.38))
        self.semantic=nn.Linear(128,13)
        self.geom=nn.Sequential(nn.Linear(k,64),nn.LayerNorm(64),nn.SiLU(),nn.Dropout(.12),nn.Linear(64,48),nn.SiLU())
        self.mix=nn.Sequential(nn.Linear(128+48+2,80),nn.LayerNorm(80),nn.SiLU(),nn.Dropout(.24),nn.Linear(80,3))
    def forward(self,v,x,c):
        a=self.img(v);logits=self.semantic(a);pr=logits.softmax(-1)
        aux=torch.stack([pr.gather(1,c[:,None])[:,0],pr[:,12]],dim=-1)
        return self.mix(torch.cat([a,self.geom(x),aux],dim=-1)),logits


def fit_predict(a,fit,b,keep,seed,epochs,save=None):
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    def cast(x,dt=torch.float32):return torch.as_tensor(x,dtype=dt,device='cuda')
    def prepare(d,mask):
        v=cast(d['visual'][mask]).flatten(1);x=cast(d['X'][mask]);c=cast(d['label'][mask],torch.long)
        return v,x,c
    v,x,c=prepare(a,fit);vv,xx,cc=prepare(b,keep)
    mu,sigma=v.mean(0),v.std(0).clamp_min(.016);mx,sx=x.mean(0),x.std(0).clamp_min(.02)
    v=((v-mu)/sigma).clamp(-6,6);vv=((vv-mu)/sigma).clamp(-6,6)
    x=((x-mx)/sx).clamp(-5,5);xx=((xx-mx)/sx).clamp(-5,5)
    tgt=cast(a['target'][fit]);cl=tgt[:,0].long();q=cast(a['y'][fit]);iou=tgt[:,2]
    targets=torch.stack([q,((iou-.45)/.50).clamp(0,1),(iou>=.5).float()],1)
    w=(.85+1.40*cast(a['X'][fit,0])**.5)[:,None]
    freq=torch.bincount(cl,minlength=13).float()
    clsweight=(400./freq.clamp_min(20)).pow(.28)
    net=Model(x.shape[1]).cuda();opt=torch.optim.AdamW(net.parameters(),lr=.0016,weight_decay=.04,fused=True)
    n=len(v);pred=[]
    for e in range(epochs):
        net.train();opt.param_groups[0]['lr']=.0016*(.2+.8*(1+np.cos(np.pi*e/epochs))*.5)
        for idx in torch.randperm(n,device='cuda').split(384):
            y,semantic=net(v[idx],x[idx],c[idx]);target=targets[idx]
            loss=F.binary_cross_entropy_with_logits(y,target,reduction='none')
            ce=F.cross_entropy(semantic,cl[idx],weight=clsweight,label_smoothing=.01)
            objective=((loss[:,0]+.45*loss[:,1]+.25*loss[:,2])*w[idx,0]).mean()+.22*ce
            opt.zero_grad(set_to_none=True);objective.backward();opt.step()
        if e+1 in {5,9,14,epochs}:
            net.eval()
            with torch.no_grad():
                result,sem=net(vv,xx,cc);prob=sem.softmax(1)
                pred.append(torch.column_stack([result.sigmoid(),prob.gather(1,cc[:,None])[:,0],prob[:,12]]).cpu().numpy())
            if save:
                torch.save(dict(weights=net.state_dict(),mean=mu,std=sigma,mean_geo=mx,std_geo=sx),str(save)+f'-{seed}-e{e+1}.pt')
    return np.mean(pred,axis=0)


def crossfit(a,b,ctx,seeds,epochs):
    groups=ctx[2];out=np.full((len(a['X']),5),np.nan)
    for f,names in enumerate(ctx[3]):
        hold=np.isin(a['names'],names);train=~hold
        assert not set(groups[n] for n in a['names'][train])&{groups[n] for n in names}
        out[hold]=np.mean([fit_predict(a,train,a,hold,seed+f,epochs) for seed in seeds],axis=0)
        print('fold',f,'fit proposals',train.sum(),'holdout',hold.sum(),flush=True)
    assert np.isfinite(out).all()
    exclude={groups[n] for n in b['names']};train=np.array([groups[n] not in exclude for n in a['names']]);valid=np.ones(len(b['names']),bool)
    return out,np.mean([fit_predict(a,train,b,valid,seed,epochs) for seed in seeds],axis=0)


def evaluate(args):
    torch.set_num_threads(2);torch.set_float32_matmul_precision('high')
    ctx=context();vlm=read_predictions(FOLD/'vlm_cp21b_cp9_val400.json');det=read_predictions(FOLD/'cp18a_val400_xc.json')
    folder=BUILD/args.name;folder.mkdir(exist_ok=True)
    data=[];hold=[];report={}
    for tag in ['two400','three53']:
        path,p=load_group(tag);_,r,base=inputs(ctx,tag)
        data.append(load(tag,path,p,ctx,vlm,det,args.side));hold.append((tag,p,r,base))
    pred=crossfit(*data,ctx,args.seeds,args.epochs)
    for (tag,p,r,base),y in zip(hold,pred):
        np.save(folder/(tag+'.npy'),y,allow_pickle=False)
        for label,src,values,t in [('nn40',p,y[:,0],.40),('nn70',p,y[:,0],.70),('add25',r,y[:,0],.25),('add50',r,y[:,0],.50),('iou',r,y[:,1],.22),('class',r,y[:,3],.10)]:
            out=update(src,values,t);m=measure(out,ctx);d=delta_metrics(m,base)
            print(tag,label,round(m['map50_95'],6),np.round([d[t] for t in ['map50_95','map50','map75','noTri','gt_weighted']],5),np.round(d['folds'],4),flush=True)
            report.setdefault(label,{})[tag]=dict(metrics=m,delta=d)
            dump(folder/(label+'-'+tag+'.json'),out);dump(folder/'report.json',report)
    print('DONE',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',default='cp28-oof');p.add_argument('--side',type=int,default=192);p.add_argument('--seeds',nargs='+',type=int,default=[2812,2847,2884]);p.add_argument('--epochs',type=int,default=17)
    evaluate(p.parse_args())
