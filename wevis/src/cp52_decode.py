"""Evaluate true detection output from CP52; batch by native visual grid only."""
from __future__ import annotations
from cp52_model import Native,fetch,processor,torch,sha,SHA,SPLIT,BUILD,BASE,CONF,ROOT52,where,split,dump
from cp32_decode import merged,use_single,Decoder,generate,header,parity
from cp32_cache import image_list
from cp32_eval import compare,as_boxes
from cp34_pool import pool
from cp30_fusion import merge
from cp45_panels import truth,read,DEST
from pool_metrics import map_on
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import time,gc,random,argparse,json,numpy as np
from pathlib import Path


def init(folder,key):
    ck=torch.load(folder/(key+'.pt'),map_location='cpu',weights_only=True);c=ck['config']
    assert c['split']==sha(SPLIT) and c['base']==SHA==sha(BASE/'model.safetensors')
    assert c['cache']==CONF==read(ROOT52/'config.json') and c['model']==sha(Path(__file__).with_name('cp52_model.py'))
    net=Native(processor(),checkpoint=False);net.restore(ck['adapters']);net.eval();merged(net);use_single(net.mm.language_model)
    return net,c


def batches(names,bs,flip,test):
    with ThreadPoolExecutor(2) as exe:
        tasks={}
        for j in range(0,len(names),bs):
            group=names[j:j+bs]
            for n in names[j:j+bs*2]:
                if n not in tasks:tasks[n]=exe.submit(fetch,n,flip,test)
            feats=[tasks.pop(n).result() for n in group]
            yield group,feats+[feats[-1]]*(bs-len(feats))


@torch.inference_mode()
def run(a):
    torch.set_num_threads(3);torch.cuda.set_per_process_memory_fraction(a.memory)
    folder=BUILD/a.name;net,c=init(folder,a.checkpoint)
    test=a.part=='test';assert not c['smoke'] or a.part=='fit'
    assert (not test or (c['full'] and not a.limit)) and (a.part!='val' or not c['full'])
    ids=sorted(image_list(a.part));ids=[n for n in ids if where(n,False,test).is_file()] if a.part=='fit' else ids
    if a.limit:ids=sorted(random.Random(3219).sample(ids,a.limit))
    cap=a.cap;predictions=[];out=folder/'decode'/a.checkpoint
    for view in a.views:
        flip='f' in view;reverse='r' in view
        pre=f'probe-{a.limit}-' if a.limit else '';dest=out/f'{pre}{a.part}-{view}-mass.json'
        spec=dict(split=a.part,view=view,checkpoint=sha(folder/(a.checkpoint+'.pt')),code=sha(__file__),cap=cap,bs=a.batch)
        doc=read(dest) if dest.exists() else dict(spec=spec,records={});assert doc['spec']==spec
        groups=defaultdict(list);t=time.time()
        for n in ids:
            if n not in doc['records']:
                grid=torch.load(where(n,flip,test),map_location='cpu',weights_only=True,mmap=True)['grid']
                groups[tuple(grid.flatten().tolist())].append(n)
        for _,names in sorted(groups.items()):
            batch=min(len(names),a.batch);ex=fetch(names[0],flip,test)
            if a.check:parity(net,ex)
            start=net.prepare(ex,header(0))[0]['inputs_embeds'].size(1)
            dec=Decoder(net,batch,((start+cap+31)//32)*32);dec.capture()
            for j,(chunk,features) in enumerate(batches(names,batch,flip,test)):
                values,steps=generate(dec,features,flip,reverse,1,'mass',cap)
                for n,r in zip(chunk,values[:len(chunk)],strict=True):doc['records'][n]=r
                if j%3==0 or len(chunk)<batch:
                    print(view,len(doc['records']),len(ids),steps,round(time.time()-t,1),round(torch.cuda.max_memory_allocated()/2**20),flush=True);dump(dest,doc)
            del dec;gc.collect();torch.cuda.empty_cache()
        dump(dest,doc);assert set(ids)==set(doc['records']) and all(z['complete'] for z in doc['records'].values())
        if a.part=='val':compare(dest,a.limit or 400)
        predictions.append(as_boxes(doc['records'],True,.8))
    q=predictions[0] if len(predictions)==1 else {n:pool([p[n] for p in predictions],[1.]*len(predictions),threshold=.56,cut=.000005)[0] for n in ids}
    key=f'{pre}{a.part}-combined-'+('-'.join(a.views));dump(out/(key+'.json'),q)
    if a.part=='val':
        from cp51_eval import cover
        g=truth();result={'solo':map_on(q,g,ids)}
        for tag in ['two400','three53']:
            for title,root in [('old',BUILD/'fold0'/f'{tag}.json'),('strong',DEST/f'strong-{tag}.json')]:
                raw=read(root);base={n:raw[n] for n in ids if n in raw}
                if len(base)<10:continue
                new=merge(base,q,weight=.25,confidence=.20,add=.18)
                x=cover(new,g);y=cover(base,g);m=map_on(new,g,sorted(base));b=map_on(base,g,sorted(base));diff=[m[k]-b[k] for k in ('map50_95','map50','map75')]
                r=dict(n=len(base),delta=diff,gain=(x&~y).sum(0).tolist(),loss=(y&~x).sum(0).tolist(),metrics=m)
                result[tag+title]=r;print(tag,title,len(base),np.round(diff,6),r['gain'],r['loss'],flush=True)
        dump(out/(key+'.metrics.json'),result)
    print('DONE',a.checkpoint,len(q),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',default='cp52-native-f0-v1');p.add_argument('--checkpoint',default='e3');p.add_argument('--part',choices=['fit','test','val'],default='val');p.add_argument('--views',nargs='+',choices=['n','f','r','fr'],default=['r']);p.add_argument('--batch',type=int,default=6);p.add_argument('--limit',type=int);p.add_argument('--cap',type=int,default=640);p.add_argument('--memory',type=float,default=.90);p.add_argument('--check',action='store_true');run(p.parse_args())
