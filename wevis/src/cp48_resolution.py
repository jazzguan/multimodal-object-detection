"""Compare visual resolutions with the same checkpoint and a locked validation sample."""
import argparse,random,time,gc
from pathlib import Path
from cp32_cache import image_list,cfg,cachepath,feature_path,sha,dump,encode,submit_one,prepare
from cp32_inputs import BUILD,BASE,SHA,processor,load_model,torch
from concurrent.futures import ThreadPoolExecutor
from cp32_eval import compare


def sample(a):
    files=image_list('val');ids=sorted(random.Random(3219).sample(sorted(files),a.limit));cc=cfg(a.edge,a.sensor,True);folder=cachepath(cc);manifest=folder/'config.json'
    if manifest.exists():
        import json
        assert json.loads(manifest.read_text())==cc
    else:dump(manifest,cc)
    pending=[n for n in ids if not feature_path(folder,n,False).exists()]
    if not pending:return
    assert sha(BASE/'model.safetensors')==SHA
    net=load_model().model;del net.language_model;net.visual.cuda();proc=processor();t0=time.time()
    with ThreadPoolExecutor(1) as w,torch.inference_mode():
        def new(n):return w.submit(prepare,proc,files[n],edge=a.edge,sensor=a.sensor,flip=False)
        nxt=new(pending[0]);
        for i,n in enumerate(pending):
            x=nxt.result()
            if i+1<len(pending):nxt=new(pending[i+1])
            v=encode(net,x,'cuda');submit_one(n,v,lambda key:feature_path(folder,key,False))
            if i in [0,7,15,len(pending)-1]:print('visual features',i+1,len(pending),v['visual'].shape,round(time.time()-t0,2),flush=True)


def run(a):
    import cp32_decode as dec
    torch.set_num_threads(3);sample(a);gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    root=BUILD/'cp32-ground-v1';key=f'{a.checkpoint}-{a.edge}-{a.sensor}'
    cap=640
    # Require a separate output path and keep the CP32 predictions intact.
    from collections import defaultdict
    from cp32_lora import fetch
    import json
    # Explicit inference loop because decode.run uses a pre-existing same-name output.
    with torch.inference_mode():
        net,conf,_=dec.load(root,a.checkpoint);cache=cachepath(cfg(a.edge,a.sensor,True));names=sorted(random.Random(3219).sample(sorted(image_list('val')),a.limit));grp=defaultdict(list)
        for n in names:
            grid=torch.load(feature_path(cache,n,False),map_location='cpu',weights_only=True,mmap=True)['grid'];grp[tuple(grid.flatten().tolist())].append(n)
        for view in a.views:
            dest=root/'decode'/key/f'probe-{a.limit}-val-{view}-mass.json';spec=dict(split='val',edge=a.edge,sensor=a.sensor,checkpoint=sha(root/(a.checkpoint+'.pt')),view=view,decoder=sha(Path(dec.__file__)),code=sha(__file__),batch=a.batch)
            doc=json.loads(dest.read_text()) if dest.exists() else dict(spec=spec,records={});assert doc['spec']==spec
            t0=time.time()
            for _,group in sorted(grp.items()):
                batch=min(len(group),a.batch);feat=fetch(cache,group[0]);start=net.prepare(feat,dec.header(0))[0]['inputs_embeds'].size(1)
                decoder=dec.Decoder(net,batch,((start+cap+31)//32)*32);decoder.capture()
                for j in range(0,len(group),batch):
                    chunk=group[j:j+batch]
                    if all(n in doc['records'] for n in chunk):continue
                    features=[fetch(cache,n) for n in chunk];features.extend([features[-1]]*(batch-len(chunk)))
                    result,steps=dec.generate(decoder,features,False,view=='r',1,'mass',cap)
                    for n,value in zip(chunk,result[:len(chunk)],strict=True):doc['records'][n]=value
                    print('probe',view,len(doc['records']),len(names),steps,round(time.time()-t0,1),round(torch.cuda.max_memory_allocated()/2**20),flush=True);dump(dest,doc)
                del decoder;gc.collect();torch.cuda.empty_cache()
            compare(dest,a.limit)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--limit',type=int,default=32);p.add_argument('--checkpoint',default='e5');p.add_argument('--edge',type=int,default=1920);p.add_argument('--sensor',type=int,default=896);p.add_argument('--batch',type=int,default=6);p.add_argument('--views',nargs='+',choices=['n','r'],default=['r']);run(p.parse_args())
