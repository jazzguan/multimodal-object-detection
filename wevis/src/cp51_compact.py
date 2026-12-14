"""CP51: Train-only feature compression for dense fusion into a query detector.
Accept only visual token caches of verified shape/model. Never fit PCA on validation or test.
"""
from __future__ import annotations
import argparse,time,sys,os,json
from concurrent.futures import ThreadPoolExecutor
import torch, numpy as np
from cp22_data import BUILD,SPLIT,split,sha,dump,ROOT

V=BUILD/'cp32-color-1280-512';D=BUILD/'cp51';VISION_KEY='5a843ab41b29946a712608a8f27e04149c5923d979d93973dac14ca4565f5f9e'


def features(n,flip=False,test=False):
    f=V/('test' if test else 'train')/('mirrored' if flip else 'normal')/(n+'.pt')
    d=torch.load(f,map_location='cpu',weights_only=True);x=d['visual'];grid=d['grid'][:,1:]//2
    if grid.tolist() not in ([[22,40],[9,16],[9,16]],[[11,20],[9,16],[9,16]]):raise ValueError(grid)
    assert x.shape==(4,int(grid.prod(1).sum()),2048);return grid,x


def stack(names,flip=False,test=False):
    with ThreadPoolExecutor(3) as workers:
        def queue(j):return workers.submit(features,names[j],flip,test)
        tasks={j:queue(j) for j in range(min(6,len(names)))}
        for j,n in enumerate(names):
            grid,x=tasks.pop(j).result()
            if j+6<len(names):tasks[j+6]=queue(j+6)
            yield n,grid,x


def clean(z):
    x=z.float();x=x/(x.square().mean(-1,keepdim=True)+.005).sqrt()
    return x.clamp(-5,5)


def dictionary(full=False):
    tag='all' if full else 'fold0';path=D/(tag+'-basis.pt');D.mkdir(exist_ok=True,parents=True)
    conf=json.loads((V/'config.json').read_text());assert conf==dict(edge=1280,sensor=512,color=True,model_sha=VISION_KEY,format=1)
    fit=sorted(split()[0] if full else split()[1]);assert len(fit)==(2000 if full else 1600)
    if path.exists():
        model=torch.load(path,map_location='cpu',weights_only=True);assert model['split']==sha(SPLIT) and model['fit']==fit and model['config']==conf
        return model
    rng=np.random.default_rng(510);sel=sorted(rng.choice(fit,520,replace=False).tolist());buf=[];t=time.time()
    for n,grid,x in stack(sel):
        count=int(grid[0].prod());ids=np.concatenate([rng.choice(count,60,replace=False),count+rng.choice(288,36,replace=False)])
        buf.append(x[:,ids,:])
    source=torch.cat(buf,1);del buf;means=[];weights=[]
    for j,z in enumerate(source):
        x=clean(z.cuda());mu=x.mean(0);x=x-mu
        cov=(x.T@x)/len(x);e,v=torch.linalg.eigh(cov.cpu())
        vals=e[-96:].clamp_min(1.e-7);weight=v[:,-96:]/vals.sqrt()[None]
        print('pca',j,len(x),round(float(vals.sum()/e.sum()),4),round(time.time()-t,1),flush=True)
        means.append(mu.cpu());weights.append(weight)
    model=dict(config=conf,split=sha(SPLIT),fit=fit,mean=torch.stack(means),weight=torch.stack(weights));tmp=path.with_suffix('.part');torch.save(model,tmp);tmp.replace(path);return model


def project_one(grid,z,mu,w):
    # 4 layers x 96 whitened components; independent modality geometry.
    x=torch.bmm(clean(z.cuda())-mu[:,None,:],w);x=x.permute(1,0,2).reshape(z.size(1),-1)
    return x.clamp(-7,7).half().cpu().numpy()


def encode(a):
    torch.set_num_threads(5);torch.set_float32_matmul_precision('high');model=dictionary(a.full);mu=model['mean'].cuda();w=model['weight'].cuda()
    tag='all' if a.full else 'fold0';basis=sha(D/f'{tag}-basis.pt');test=a.part=='test'
    if test:
        if not a.full:raise ValueError('Test requires a final recipe and full training basis')
        ids=sorted(p.stem for p in (ROOT/'data/Test1000/visible').iterdir() if p.suffix.lower() in ['.jpg','.png','.jpeg']);assert len(ids)==1000
    else:ids=sorted(split()[0] if a.part=='train' else split()[2] if a.part=='val' else split()[1])
    for flip in a.flip:
        root=D/tag/('test' if test else 'train')/('mirror' if flip else 'normal');root.mkdir(parents=True,exist_ok=True);info=root/'manifest.json'
        cfg=dict(basis=basis,flip=flip,test=test,encoder=sha(__file__))
        if info.exists():assert json.loads(info.read_text())==cfg
        else:dump(info,cfg)
        names=[n for n in ids if not (root/(n+'.npy')).is_file()];t=time.time()
        for j,(n,grid,z) in enumerate(stack(names,bool(flip),test),1):
            x=project_one(grid,z,mu,w);assert np.isfinite(x).all();tmp=root/(n+'.tmp.npy');np.save(tmp,x,allow_pickle=False);tmp.replace(root/(n+'.npy'))
            if j%250==0 or j==len(names):print(tag,a.part,flip,j,len(names),round(time.time()-t,1),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--full',action='store_true');p.add_argument('--part',choices=('fit','val','train','test'),default='train');p.add_argument('--flip',type=int,nargs='+',choices=(0,1),default=[0,1]);encode(p.parse_args())
