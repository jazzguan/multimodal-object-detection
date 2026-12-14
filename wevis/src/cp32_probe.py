"""Assess supplied boxes by teacher forcing a canonical grounding answer.

Proposal IDs are preserved across coordinates, class order and horizontal views.
At each coordinate, keep the decoder's probability near the proposed place,
its preferred subpixel displacement conditional on that region, and ambiguity.
"""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
from cp32_lora import Grounder,processor,fetch,torch,cachepath,cfg,COORD,F
from cp32_inputs import BUILD,ROOT,CLASS_NAMES,SHA,sha,SPLIT,dump


def serialize(rows,flip=False,reverse=False,cut=.055,limit=50):
    groups=[[] for _ in range(12)]
    order=list(range(12))[::-1 if reverse else 1]
    for j,(c,x,y,w,h,conf) in enumerate(rows):
        if j>=limit or conf<cut:continue
        if flip:x=1.-x
        x1=int(np.clip(round(1000*(x-w/2)),0,999));y1=int(np.clip(round(1000*(y-h/2)),0,999))
        x2=int(np.clip(round(1000*(x+w/2)),x1+1,1000));y2=int(np.clip(round(1000*(y+h/2)),y1+1,1000))
        groups[int(c)].append(((x1,y1,x2,y2),j))
    keys=[];targets=[];answers=[]
    for c in order:
        body=[]
        for v,j in sorted(groups[c]):
            keys.append(j);targets.append(list(v));body.append(''.join(f'<{z}>' for z in v))
        answers.append(f"<ref>{CLASS_NAMES[c]}</ref><box>{','.join(body) or 'none'}</box>")
    return ', '.join(answers)+'<|im_end|>',order,keys,targets


@torch.no_grad()
def probe(net,features,rows,flip=False,reverse=False,cut=.055):
    answer,order,keys,targets=serialize(rows,flip,reverse,cut)
    if not keys:return []
    args,truth,start=net.prepare(features,answer,order)
    positions=(truth>=COORD)&(truth<=COORD+1000)
    assert (truth[positions]-COORD).view(-1,4).tolist()==targets
    h=net.mm.language_model(**args,use_cache=False,return_dict=True).last_hidden_state
    logits=F.linear(h[0,start-1:-1][positions.to(h.device)],net.proj).float()
    prob=logits.softmax(-1)[:,:1001]
    coords=torch.tensor(targets,device=h.device).float()
    width=(coords[:,2:]-coords[:,:2]).repeat(1,2).reshape(-1,1)
    dist=torch.arange(1001,device=h.device).float()[None,:]-coords.reshape(-1,1)
    local=prob*(dist.abs()<=(.15*width+2.5).clamp(3.,33.))
    mass=local.sum(1);w=local/mass.clamp(min=1e-8)[:,None]
    mu=(w*dist).sum(1);sigma=((w*dist.square()).sum(1)-mu.square()).clamp_min(0.).sqrt()
    side=torch.stack([mu/width[:,0],sigma/width[:,0],mass,prob.sum(1)],1).view(-1,4,4).cpu().numpy()
    if flip:
        side=side[:,[2,1,0,3],:];side[:,[0,2],0]*=-1
    return [[j,*z.T.reshape(-1).tolist()] for j,z in zip(keys,side,strict=True)]


def run(a):
    torch.set_num_threads(3);root=BUILD/a.name;model_path=root/(a.checkpoint+'.pt')
    if a.memory:torch.cuda.set_per_process_memory_fraction(a.memory)
    ck=torch.load(model_path,map_location='cpu',weights_only=True);conf=ck['config']
    assert conf['model']==SHA and conf['split']==sha(SPLIT) and not conf['smoke']
    proc=processor();net=Grounder(proc,conf['rank'],checkpoint=False,first=conf['first'])
    net.restore(ck['adapters']);net.eval()
    assert sha(ROOT/'work/external/wevis-one-2b/model.safetensors')==SHA
    folder=cachepath(cfg(conf['edge'],conf['sensor'],not conf['gray']))
    for tag in a.tags:
        test=tag=='test'
        if test:
            from zipfile import ZipFile
            from cp20_area_package import parse
            source=BUILD/'CP24-R65-56938/results.zip'
            with ZipFile(source) as z:prior=parse(z)
        else:
            source=BUILD/'cp24-rank'/('all-65-'+tag+'.json')
            prior=json.loads(source.read_text())
        assert len(prior)=={'test':1000,'three53':53,'two400':400}[tag]
        names=sorted(prior)[:a.limit];out=root/'probe'/a.checkpoint
        for view in a.views:
            flip='f' in view;reverse='r' in view
            dest=out/f'{tag}-{view}.json'
            if a.limit:dest=out/f'smoke-{tag}-{view}-{a.limit}.json'
            spec=dict(source=sha(source),checkpoint=sha(model_path),cut=a.cut,flip=flip,reverse=reverse,version=sha(__file__))
            result=json.loads(dest.read_text()) if dest.exists() else dict(info=spec,rows={})
            assert result['info']==spec
            start=time.time();todo=[n for n in names if n not in result['rows']]
            for j,n in enumerate(todo,1):
                f=fetch(folder,n,flip,test)
                result['rows'][n]=probe(net,f,prior[n],flip,reverse,a.cut)
                if j%50==0 or j==len(todo):
                    print(tag,view,j,len(todo),round(time.time()-start,1),round(torch.cuda.max_memory_allocated()/2**20),flush=True)
                    dump(dest,result)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('--checkpoint',required=True)
    p.add_argument('--tags',nargs='+',choices=['two400','three53','test'],default=['two400','three53']);p.add_argument('--limit',type=int)
    p.add_argument('--memory',type=float);p.add_argument('--cut',type=float,default=.055);p.add_argument('--views',nargs='+',choices=['n','f','r','fr'],default=['n','r']);run(p.parse_args())
