"""Save exact bfloat16 visual features for repeated WeVisOne LoRA passes."""
import argparse,json,time
from concurrent.futures import ThreadPoolExecutor
from cp32_inputs import (BASE,BUILD,ROOT,SPLIT,SHA,torch,split,dump,sha,load_model,processor,prepare,text)


def cfg(edge,sensor,color):
    return dict(edge=edge,sensor=sensor,color=color,model_sha=SHA,format=1)


def cachepath(config):
    s='color' if config['color'] else 'gray'
    return BUILD/f"cp32-{s}-{config['edge']}-{config['sensor']}"


def feature_path(folder,n,flip,test=False):
    return folder/('test' if test else 'train')/('mirrored' if flip else 'normal')/(n+'.pt')


def image_list(subset,fold=0):
    if subset=='test':
        names={p.stem:p.name for p in (ROOT/'data/Test1000/visible').iterdir() if p.suffix.lower() in ['.jpg','.png','.jpeg']}
        assert len(names)==1000
        return names
    meta,tr,va=split(fold)
    return {n:meta[n]['name'] for n in (tr if subset=='fit' else va)}


@torch.no_grad()
def encode(model,pack,device):
    grid=pack.image_grid_thw
    out=model.get_image_features(pack.pixel_values.to(device,dtype=torch.bfloat16),grid.to(device),return_dict=True)
    stacked=torch.stack([torch.cat(out.pooler_output,0),*out.deepstack_features]).cpu()
    assert stacked.shape==(4,int(grid.prod(1).sum())//4,2048) and stacked.dtype==torch.bfloat16
    assert torch.isfinite(stacked).all()
    return dict(grid=grid,visual=stacked)


def submit_one(n,values,where):
    path=where(n);path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix('.part');torch.save(values,tmp);tmp.replace(path)


def cache(a):
    torch.set_num_threads(3)
    if a.device=='cuda' and a.memory:torch.cuda.set_per_process_memory_fraction(a.memory)
    conf=cfg(a.edge,a.sensor,not a.gray);folder=cachepath(conf)
    manifest=folder/'config.json'
    if manifest.exists():assert json.loads(manifest.read_text())==conf
    else:dump(manifest,conf)
    if sha(BASE/'model.safetensors')!=SHA:raise RuntimeError('Wrong checkpoint')
    proc=processor();net=load_model().model
    del net.language_model
    net.visual.to(a.device)
    for subset in a.split:
        files=image_list(subset);test=subset=='test'
        for flip in a.flip:
            def where(n):return feature_path(folder,n,flip,test)
            def make(n):return prepare(proc,files[n],edge=a.edge,sensor=a.sensor,flip=flip,color=not a.gray,test=test)
            names=sorted(files)[:a.limit];pending=[n for n in names if not where(n).is_file()]
            print('cache',subset,flip,'existing',len(names)-len(pending),'remaining',len(pending),flush=True)
            start=time.time();ntok=0
            with ThreadPoolExecutor(max_workers=1) as pool,ThreadPoolExecutor(max_workers=1) as io:
                task=pool.submit(make,pending[0]) if pending else None;writer=None
                for j,n in enumerate(pending,1):
                    pack=task.result()
                    if j<len(pending):task=pool.submit(make,pending[j])
                    if j<=3:
                        ids,types,_=text(proc,pack.image_grid_thw)
                        assert torch.equal(ids,pack.input_ids) and torch.equal(types,pack.mm_token_type_ids)
                    data=encode(net,pack,a.device);ntok+=data['visual'].size(1)
                    if writer:writer.result()
                    writer=io.submit(submit_one,n,data,where)
                    if j==1 or j%50==0 or j==len(pending):
                        print(subset,flip,j,len(pending),round(time.time()-start,2),'avg_tokens',round(ntok/j),
                              'peak',round(torch.cuda.max_memory_allocated()/2**20) if a.device=='cuda' else 0,flush=True)
                if writer:writer.result()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--edge',type=int,default=1280);p.add_argument('--sensor',type=int,default=512)
    p.add_argument('--split',nargs='+',choices=['fit','val','test'],default=['fit','val'])
    p.add_argument('--flip',type=int,nargs='+',choices=[0,1],default=[0]);p.add_argument('--limit',type=int)
    p.add_argument('--gray',action='store_true');p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--memory',type=float)
    cache(p.parse_args())
