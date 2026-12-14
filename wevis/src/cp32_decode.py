"""Generate independent WeVisOne detections. The prompt contains no proposal boxes.

The prompt prefill and all visual positions use the original trained stack. The
single-token path has preallocated KV storage; two queries sharing one KV head
are mapped to the query-length dimension to avoid replicating a long context.
"""
from __future__ import annotations
import argparse, gc, json, math, time, random
from collections import defaultdict, deque
from pathlib import Path
import numpy as np
from cp32_lora import Grounder, processor, torch, cachepath, cfg, fetch, F, LowRank
from cp32_inputs import BASE, BUILD, CLASS_NAMES, COORD, SHA, SPLIT, sha, dump, split
from cp32_cache import image_list, feature_path


class StaticKV:
    def __init__(self, model, batch, capacity):
        conf = model.config
        shape = (2, len(model.layers), batch, conf.num_key_value_heads, capacity, conf.head_dim)
        self.data = torch.zeros(shape, device='cuda', dtype=torch.bfloat16)
        self.index = torch.zeros(1, device='cuda', dtype=torch.long)
        self.pos = torch.zeros((3, batch, 1), device='cuda', dtype=torch.long)
        self.slots = torch.arange(capacity, device='cuda')

    def insert(self, row, cache):
        size = cache.get_seq_length()
        assert size < self.data.size(-2)
        for j, layer in enumerate(cache.layers):
            to = self.data[:, j, row:row+layer.keys.shape[0], :, :size]
            to[0].copy_(layer.keys)
            to[1].copy_(layer.values)

    def update(self, key, value, j):
        k, v = self.data[:,j].unbind(0)
        k.index_copy_(2, self.index, key)
        v.index_copy_(2, self.index, value)
        return k,v


def single_query(module, query, key, value, attention_mask, dropout=0., scaling=None, **kw):
    if query.size(2) != 1:
        from cp32_attention import explicit_sdpa
        return explicit_sdpa(module,query,key,value,attention_mask,dropout=dropout,scaling=scaling,**kw)
    b,heads,_,dim = query.shape
    grouped = query.reshape(b, key.size(1), heads//key.size(1), dim)
    vals = F.scaled_dot_product_attention(grouped, key, value, attn_mask=attention_mask, scale=scaling)
    return vals.reshape(b,1,heads,dim),None


def use_single(lm):
    from transformers.modeling_utils import AttentionInterface
    from transformers.masking_utils import AttentionMaskInterface, sdpa_mask
    name='cp32_single_query'
    AttentionInterface.register(name, single_query)
    AttentionMaskInterface.register(name, sdpa_mask)
    lm.config._attn_implementation=name


def merged(net):
    for layer in net.mm.language_model.layers:
        attn=layer.self_attn
        for attr in ('q_proj','k_proj','v_proj','o_proj'):
            w=getattr(attn,attr)
            if not isinstance(w,LowRank):continue
            update=w.up.weight.float() @ w.down.weight.float()
            w.linear.weight.copy_(w.linear.weight.float()+2.*update)
            setattr(attn,attr,w.linear)
    net.base_trainables=[]


class Decoder:
    def __init__(self, net, batch, capacity):
        self.net=net
        self.lm=net.mm.language_model
        self.batch=batch
        self.kv=StaticKV(self.lm, batch, capacity)
        self.embedding=net.embedding.weight[net.to_native].cuda().contiguous()
        self.tokens=torch.zeros(batch,device='cuda',dtype=torch.long)
        self.graph=None
        self.steps=0

    def forward(self):
        x=self.embedding.index_select(0,self.tokens)[:,None,:]
        cache=self.kv
        rope=self.lm.rotary_emb(x,cache.pos)
        mask=torch.where(cache.slots<=cache.index,0.,-float('inf')).to(x.dtype)[None,None,None,:]
        for layer in self.lm.layers:
            x=layer(x,position_embeddings=rope,attention_mask=mask,past_key_values=cache)
        logits=F.linear(self.lm.norm(x[:,0]),self.net.proj).float()
        cache.index.add_(1);cache.pos.add_(1)
        return logits

    def capture(self):
        s=torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):self.forward()
        torch.cuda.current_stream().wait_stream(s)
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):self.outputs=self.forward()

    def next(self,tok):
        assert self.steps < self.kv.data.size(-2)
        self.steps+=1
        self.tokens.copy_(torch.as_tensor(tok,dtype=torch.long))
        if self.graph is None:return self.forward()
        self.graph.replay()
        return self.outputs

    def prefill(self,features,header,order,micro):
        logits=[];starts=[];lengths=[]
        for from_ in range(0,len(features),micro):
            packs=[self.net.prepare(f,header,order)[0] for f in features[from_:from_+micro]]
            cat=lambda k,dim=0:torch.cat([p[k] for p in packs],dim)
            pos=cat('position_ids',1)
            stacks=[torch.cat([p['deepstack_visual_embeds'][i] for p in packs]) for i in range(3)]
            out=self.lm(inputs_embeds=cat('inputs_embeds'),position_ids=pos,visual_pos_masks=cat('visual_pos_masks'),
                        deepstack_visual_embeds=stacks,use_cache=True,return_dict=True)
            self.kv.insert(from_,out.past_key_values)
            starts.append(pos.amax((0,2))+1);lengths.append(pos.shape[-1])
            logits.append(F.linear(out.last_hidden_state[:,-1],self.net.proj).float())
            del out
        assert len(set(lengths))==1 and len(features)==self.batch
        self.steps=lengths[0]
        self.kv.index.fill_(self.steps)
        self.kv.pos.copy_(torch.cat(starts).view(1,-1,1).expand(3,-1,-1))
        return torch.cat(logits)


def header(c):return f'<ref>{CLASS_NAMES[c]}</ref><box>'


class Sequence:
    """Force punctuation and prompt order, let the model choose presence, count and coordinates."""
    def __init__(self,net,order,flip,mode='greedy',limit=100):
        def ids(s):
            local=net.to_local[net.proc.tokenizer.encode(s,add_special_tokens=False)].tolist()
            assert min(local)>=0
            return local
        self.order=order;self.flip=flip;self.mode=mode;self.limit=limit
        self.headers=[ids(', '+header(c)) for c in order]
        self.none, self.stop, self.more, self.end=[ids(x)[0] for x in ('none','</box>',',','<|im_end|>')]
        self.queue=deque();self.done=False;self.rows=[];self.at=0;self.phase='first'
        self.box=[];self.stats=[];self.p=1.;self.history=[];self.duplicates=0

    def advance(self):
        self.at+=1;self.phase='first';self.p=1.
        if self.at==len(self.order) or len(self.rows)>=self.limit:self.done=True
        else:self.queue.extend(self.headers[self.at])

    def consume(self,prob):
        if self.queue:return self.queue.popleft()
        if self.done:return self.end
        if self.phase=='more':
            cont=float(prob[self.more]/max(prob[self.more]+prob[self.stop],1e-20))
            self.p*=cont
            if cont<.5 or self.duplicates>=2 or len(self.rows)>=self.limit:
                self.duplicates=0;self.advance();return self.stop
            self.phase='coord';return self.more
        coords=prob[:1001]
        if self.phase=='first':
            mass=float(coords.sum());empty=float(prob[self.none])
            self.p=mass/max(mass+empty,1e-20)
            take=(coords.max()>empty if self.mode=='greedy' else self.p>=.5)
            if not take:
                self.queue.append(self.stop);self.advance();return self.none
            self.phase='coord'
        idx=len(self.box)
        low=self.box[idx-2]+1 if idx>=2 else 0
        high=1001 if idx>=2 else 1000
        value=low+int(np.argmax(coords[low:high]))
        self.box.append(value)
        near=coords[max(value-6,0):value+7].astype(float)
        delta=np.arange(len(near))+max(value-6,0)-value
        avg=float(near@delta/max(near.sum(),1e-20))
        std=math.sqrt(max(float(near@(delta*delta)/max(near.sum(),1e-20))-avg**2,0.))
        self.stats.append([float(prob[value]),float(near.sum()),avg,std])
        if len(self.box)==4:
            self.record();self.phase='more';self.box=[];self.stats=[]
        return value

    def record(self):
        x1,y1,x2,y2=self.box
        if self.flip:
            x1,x2=1000-x2,1000-x1
            self.stats[0],self.stats[2]=self.stats[2],self.stats[0]
            for k in [0,2]:self.stats[k][2]*=-1
        box=[self.order[self.at],(x1+x2)/2000.,(y1+y2)/2000.,(x2-x1)/1000.,(y2-y1)/1000.]
        if any(r['box'][:5]==box for r in self.rows):self.duplicates+=1;return
        self.duplicates=0
        stats=np.array(self.stats)
        geo=np.exp(np.log(stats[:,:2].clip(1.e-15,1.)).mean(0))
        self.rows.append(dict(box=[*box,float(min(self.p*geo[0],1.))],presence=self.p,
                              local=float(geo[1]),shift=stats[:,2].tolist(),sigma=stats[:,3].tolist()))


def generate(decoder,features,flip,reverse,micro,mode,cap):
    order=list(range(12))[::-1 if reverse else 1]
    logits=decoder.prefill(features,header(order[0]),order,micro)
    seqs=[Sequence(decoder.net,order,flip,mode) for _ in features]
    for j in range(cap):
        prob=logits.softmax(-1).cpu().numpy()
        tokens=[s.consume(p) for p,s in zip(prob,seqs,strict=True)]
        if all(s.done for s in seqs):break
        logits=decoder.next(tokens)
    if not np.isfinite(prob).all():raise ValueError('Nonfinite scores')
    return [dict(rows=s.rows,complete=s.done) for s in seqs],j+1


def load(root,checkpoint,merge=True):
    path=root/(checkpoint+'.pt')
    ck=torch.load(path,map_location='cpu',weights_only=True)
    conf=ck['config'];assert conf['model']==SHA and conf['split']==sha(SPLIT)
    assert sha(BASE/'model.safetensors')==SHA
    net=Grounder(processor(),conf['rank'],checkpoint=False,first=conf['first'])
    net.restore(ck['adapters']);net.eval()
    if merge:merged(net)
    use_single(net.mm.language_model)
    return net,conf,cachepath(cfg(conf['edge'],conf['sensor'],not conf['gray']))


@torch.inference_mode()
def parity(net,features,graph=True):
    """Compare a teacher-forced full prefix with the actual cached decoding path."""
    order=list(range(12));base=header(0);tail='<10><20><44><56></box>, '+header(1)+'none</box>'
    args,t,start=net.prepare(features,base+tail,order)
    count=len(net.proc.tokenizer.encode(base,add_special_tokens=False))
    reference=net.mm.language_model(**args,use_cache=False).last_hidden_state[:,start+count-1:]
    expected=F.linear(reference[0],net.proj).float()
    decoder=Decoder(net,1,((start+len(t)+31)//32)*32)
    if graph:decoder.capture()
    logits=decoder.prefill([features],base,order,1)
    outs=[logits.clone()]
    for z in net.to_local[t[count:]].tolist():outs.append(decoder.next([z]).clone())
    actual=torch.cat(outs)
    assert actual.shape==expected.shape
    err=(actual-expected).norm()/expected.norm()
    kl=F.kl_div(actual.log_softmax(-1),expected.softmax(-1),reduction='batchmean')
    agree=(actual.argmax(-1)==expected.argmax(-1)).float().mean()
    print('parity',len(outs),'relative',float(err),'mean_kl',float(kl),'top1',float(agree),flush=True)
    if not (err<.04 and kl<.025):raise RuntimeError('Cached predictions mismatch')


@torch.inference_mode()
def run(a):
    torch.set_num_threads(3)
    if a.memory:torch.cuda.set_per_process_memory_fraction(a.memory)
    root=BUILD/a.name;path=root/(a.checkpoint+'.pt')
    net,conf,folder=load(root,a.checkpoint,not a.no_merge)
    test=a.split=='test';items=sorted(image_list(a.split))
    if a.limit:items=sorted(random.Random(3219).sample(items,a.limit))
    if test:assert not a.limit and not conf['smoke'] and a.checkpoint!='last'
    if a.check:
        parity(net,fetch(folder,items[0],False,test),not a.eager)
        gc.collect();torch.cuda.empty_cache()
    for view in a.views:
        flip='f' in view;reverse='r' in view
        dest=root/'decode'/a.checkpoint/f'{a.split}-{view}-{a.mode}.json'
        if a.limit:dest=dest.with_name('probe-'+str(a.limit)+'-'+dest.name)
        spec=dict(checkpoint=sha(path),version=sha(__file__),attention=sha(Path(__file__).with_name('cp32_attention.py')),
                  mode=a.mode,view=view,split=a.split,batch=a.batch,micro=a.micro,cap=a.cap,merged=not a.no_merge)
        data=json.loads(dest.read_text()) if dest.exists() else dict(spec=spec,records={})
        if data['spec']!=spec:raise RuntimeError('Stale predictions: '+str(dest))
        groups=defaultdict(list)
        for n in items:
            if n not in data['records']:
                # Serialization size contains file-name padding. Group by actual
                # visual grid instead; mmap skips the large embedding arrays.
                grid=torch.load(feature_path(folder,n,flip,test),map_location='cpu',weights_only=True,mmap=True)['grid']
                groups[tuple(grid.flatten().tolist())].append(n)
        print('view',view,'pending',[(k,len(v)) for k,v in groups.items()][:8],flush=True)
        start=time.time();nb=len(data['records'])
        for _,names in sorted(groups.items()):
            batch=min(len(names),a.batch)
            example=fetch(folder,names[0],flip,test)
            capacity=((net.prepare(example,header(0))[0]['inputs_embeds'].size(1)+a.cap+31)//32)*32
            decoder=Decoder(net,batch,capacity)
            if not a.eager:decoder.capture()
            for j in range(0,len(names),batch):
                group=names[j:j+batch]
                features=[fetch(folder,n,flip,test) for n in group]
                assert all(torch.equal(f['grid'],example['grid']) for f in features)
                features.extend([features[-1]]*(batch-len(features)))
                samples,steps=generate(decoder,features,flip,reverse,a.micro,a.mode,a.cap)
                nb+=len(group)
                for name,result in zip(group,samples):data['records'][name]=result
                if j%(batch*3)==0 or j+batch>=len(names):
                    print(view,nb,'/',len(items),'steps',steps,'boxes',sum(len(r['rows']) for r in samples),
                          'secs',round(time.time()-start,1),'MiB',round(torch.cuda.max_memory_allocated()/2**20),flush=True)
                    dump(dest,data)
            del decoder;gc.collect();torch.cuda.empty_cache()
        assert set(data['records'])==set(items)
        ids=[n for n,r in data['records'].items() if not r['complete']]
        print('completed',view,'truncated',len(ids),ids[:8],flush=True)
        if ids:raise ValueError('Review cap before using this view')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--name',default='cp32-ground-v1');p.add_argument('--checkpoint',required=True)
    p.add_argument('--views',nargs='+',choices=['n','f','r','fr'],default=['n'])
    p.add_argument('--split',default='val',choices=['val','test','fit'])
    p.add_argument('--mode',default='greedy',choices=['greedy','mass'])
    p.add_argument('--batch',type=int,default=12);p.add_argument('--micro',type=int,default=2)
    p.add_argument('--cap',type=int,default=640);p.add_argument('--memory',type=float)
    p.add_argument('--limit',type=int);p.add_argument('--check',action='store_true')
    p.add_argument('--eager',action='store_true');p.add_argument('--no-merge',action='store_true')
    run(p.parse_args())
