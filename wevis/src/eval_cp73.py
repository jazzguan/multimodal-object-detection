"""Run real 4B autoregressive inference only on the held-out 400 images after training."""
from collections import defaultdict
import gc,time,argparse,json
from cp73_4b import torch,Four,OUT,BASE,sha,SHA,split,dump,SPLIT,prepare
from cp32_decode import Decoder,generate,header,use_single,parity
from cp32_eval import compare,as_boxes
from cp45_panels import truth,read,DEST,BUILD
from cp55_route import transfer
from cp30_fusion import merge
from cp63_supplement import matches
from pool_metrics import map_on


@torch.inference_mode()
def evaluate(epoch,batch):
    torch.set_num_threads(3)
    ck=OUT/f'e{epoch}.pt'
    state=torch.load(ck,weights_only=True,map_location='cpu')
    cfg=state['config']
    assert state['step']==epoch*400 and cfg['sha']==SHA==sha(BASE/'model.safetensors')
    assert cfg['split']==sha(SPLIT) and not cfg['smoke']
    meta,_,val=split()
    fold_info=read(BUILD.parents[1]/'fold0/images.json')
    net=Four()
    net.restore(state['adapters'])
    net.eval()
    net.mm.language_model.gradient_checkpointing_disable()
    use_single(net.mm.language_model)
    dest=OUT/f'val400-e{epoch}.json'
    spec=dict(split='val',model=sha(ck),view='normal',batch=batch,mode='mass')
    doc=read(dest) if dest.exists() else dict(spec=spec,records={})
    assert doc['spec']==spec
    t=time.monotonic()
    pending=defaultdict(list)
    decoders={}
    checked=False

    def flush(group,limit):
        nonlocal checked
        ns,feats=zip(*group)
        if not checked:
            parity(net,feats[0])
            checked=True
        start=net.prepare(feats[0],header(0))[0]['inputs_embeds'].size(1)
        key=(start,limit)
        if key not in decoders:
            decoders.clear()
            gc.collect()
            torch.cuda.empty_cache()
            dec=Decoder(net,batch,((start+limit+31)//32)*32)
            dec.capture()
            decoders[key]=dec
        padded=list(feats)+[feats[-1]]*(batch-len(ns))
        values,steps=generate(decoders[key],padded,False,False,1,'mass',limit)
        for n,v in zip(ns,values):
            if v['complete']:
                doc['records'][n]=v
        dump(dest,doc)
        print('val',len(doc['records']),'/400',steps,'tokens',round(time.monotonic()-t,2),'s',round(torch.cuda.max_memory_allocated()/2**20),'MiB',flush=True)

    for cap in [720,1152]:
        for n in sorted(val,key=lambda n:(fold_info[n]['width'],n)):
            if n in doc['records']:
                continue
            pack=prepare(net.proc,meta[n]['name'],edge=cfg['edge'],sensor=cfg['sensor'],flip=False,color=True)
            feat=net.features(pack)
            group=pending[tuple(feat['grid'].flatten().tolist())]
            group.append((n,feat))
            if len(group)==batch:
                flush(group,cap)
                group.clear()
        for group in pending.values():
            if group:
                flush(group,cap)
                group.clear()
        if len(doc['records'])==400:
            break
    assert sorted(doc['records'])==sorted(val)
    compare(dest,400)
    p=as_boxes(doc['records'],True,.8)
    gt=truth()
    report={}
    for tag in ('two400','three53'):
        base=transfer(read(BUILD/f'fold0/{tag}.json'),read(DEST/f'cp37-{tag}.json'))
        combo=merge(base,p,weight=.25,confidence=.20,add=.18)
        first,second=[map_on(v,gt,sorted(base)) for v in (base,combo)]
        report[tag]=dict(before=first['map50_95'],after=second['map50_95'],net=(matches(combo,gt)-matches(base,gt)).tolist())
        print(tag,report[tag],flush=True)
    dump(OUT/f'combo-e{epoch}.json',report)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--epoch',type=int,default=6)
    parser.add_argument('--batch',type=int,default=3)
    a=parser.parse_args()
    evaluate(a.epoch,a.batch)
