"""Direct tri-modal WeVisOne 4B adaptation, no CP21b delta or prior detection boxes."""
import argparse,math,random,time,os,json
from concurrent.futures import ThreadPoolExecutor
import cp32_inputs as inputs
from cp32_inputs import torch,BUILD,sha,SPLIT,split,dump,labels,target,prepare
from cp32_lora import Grounder,LowRank,grammar,nn
from cp32_attention import enable
from train_cp32 import save

BASE=BUILD.parent/'cp21b/base'
SHA='002c3ac0783af7c86dc28b282c84dd4bcd0c29dcb3b5e0d584492fe3212acb4a'
inputs.BASE=BASE
OUT=BUILD/'cp73-wevis4b-f0'


class QLinear(nn.Module):
    """Frozen row-wise weight-only quantization; checkpointing recomputes BF16 products."""
    def __init__(self,layer):
        super().__init__()
        w=layer.weight.detach().cuda().float()
        assert layer.bias is None
        self.in_features=layer.in_features
        self.out_features=layer.out_features
        s=w.abs().amax(1,keepdim=True).clamp_min(1e-8)/127.
        self.register_buffer('q',(w/s).round().clamp(-127,127).to(torch.int8))
        self.register_buffer('s',s.bfloat16())

    def forward(self,x):
        return nn.functional.linear(x,self.q.to(x.dtype)*self.s)


class Four(Grounder):
    def __init__(self):
        nn.Module.__init__(self)
        self.device='cuda'
        self.proc=inputs.processor()
        from transformers import Qwen3VLForConditionalGeneration
        original,info=Qwen3VLForConditionalGeneration.from_pretrained(BASE,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa',output_loading_info=True)
        assert not any(info.values()),str(info)[:500]
        original.eval().requires_grad_(False)
        vocab=grammar(self.proc.tokenizer)
        self.to_local=torch.full((original.lm_head.weight.shape[0],),-1,dtype=torch.long)
        self.to_local[vocab]=torch.arange(len(vocab))
        self.to_native=vocab
        self.proj=original.lm_head.weight.detach().index_select(0,vocab).cuda()
        self.mm=original.model
        lm=self.mm.language_model
        self.embedding=lm.embed_tokens
        lm.embed_tokens=None
        self.mm.visual.cuda().eval()
        for layer in lm.layers:
            for k in ('up_proj','gate_proj','down_proj'):
                setattr(layer.mlp,k,QLinear(getattr(layer.mlp,k)))
            for k in ('q_proj','k_proj','v_proj','o_proj'):
                setattr(layer.self_attn,k,LowRank(QLinear(getattr(layer.self_attn,k)),16))
        self.attention=enable(lm)
        lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        lm.cuda()
        self.base_trainables=[p for p in self.parameters() if p.requires_grad]
        assert len(self.base_trainables)==288
        torch.cuda.empty_cache()

    @torch.no_grad()
    def features(self,pack):
        grid=pack.image_grid_thw
        out=self.mm.get_image_features(pack.pixel_values.to('cuda',dtype=torch.bfloat16),grid.cuda(),return_dict=True)
        v=torch.stack([torch.cat(out.pooler_output,0),*out.deepstack_features])
        assert v.shape==(4,int(grid.prod(1).sum())//4,2560)
        return dict(grid=grid,visual=v.cpu())


def stream(net,names,meta,epoch,edge,sensor,skip):
    rng=random.Random(73000+epoch)
    specs=[]
    for n in names:
        flip=rng.random()<.5
        order=list(range(12))
        if rng.random()<.5:
            order.reverse()
        specs.append((n,flip,order))
    def load(spec):
        n,flip,order=spec
        pack=prepare(net.proc,meta[n]['name'],edge=edge,sensor=sensor,flip=flip,color=True)
        return n,pack,target(n,flip,order),order
    with ThreadPoolExecutor(1) as worker:
        future=worker.submit(load,specs[skip])
        for i in range(skip,len(names)):
            x=future.result()
            if i+1<len(names):
                future=worker.submit(load,specs[i+1])
            yield x


def train(a):
    torch.set_num_threads(4)
    torch.manual_seed(7300)
    print('base',BASE,flush=True)
    assert sha(BASE/'model.safetensors')==SHA
    meta,tr,va=split()
    folder=OUT if not a.smoke else BUILD/'cp73-smoke'
    folder.mkdir(exist_ok=True)
    cfg=dict(sha=SHA,split=sha(SPLIT),edge=a.edge,sensor=a.sensor,epochs=a.epochs,rank=16,accum=4,lr=1e-4,smoke=a.smoke)
    last=folder/'last.pt'
    if last.exists() and not a.resume and not a.smoke:
        raise RuntimeError('Use --resume')
    net=Four()
    net.train()
    net.mm.visual.eval()
    opt=torch.optim.AdamW(net.base_trainables,lr=cfg['lr'],weight_decay=.005,fused=True)
    step=0
    if a.resume:
        ck=torch.load(last,weights_only=True,map_location='cpu')
        assert ck['config']==cfg
        net.restore(ck['adapters'])
        opt.load_state_dict(ck['optimizer'])
        step=ck['step']
        del ck
    dump(folder/'config.json',cfg)
    print('parameters',sum(p.numel() for p in net.base_trainables),'resident',round(torch.cuda.memory_allocated()/2**20),flush=True)
    clock=time.monotonic()
    for e in range(1+step//400,1+(1 if a.smoke else a.epochs)):
        names=sorted(tr)
        random.Random(73+e).shuffle(names)
        if a.smoke:
            names=[max(tr,key=lambda n:len(labels(n))),*names[:7]]
        skip=(step%400)*4
        values=[]
        for j,(n,pack,ans,order) in enumerate(stream(net,names,meta,e,a.edge,a.sensor,skip),1+skip):
            visual=net.features(pack)
            loss,terms=net.loss(visual,ans,order,smooth=.12)
            (loss/4).backward()
            values.append(torch.cat([loss.detach()[None],terms]))
            if a.smoke:
                print('smoke',j,n,visual['visual'].shape,round(loss.item(),4),round(torch.cuda.max_memory_allocated()/2**20),flush=True)
            if j%4:
                continue
            step+=1
            norm=float(torch.nn.utils.clip_grad_norm_(net.base_trainables,1.,error_if_nonfinite=True))
            assert norm>0
            lr=cfg['lr']*min(1.,step/60)*(.6+.4*math.cos(math.pi*step/(400*a.epochs)))
            for group in opt.param_groups:
                group['lr']=lr
            opt.step()
            opt.zero_grad(set_to_none=True)
            if step==1 or step%5==0 or a.smoke:
                avg=torch.stack(values).mean(0).tolist()
                values=[]
                state=dict(epoch=e,example=j,step=step,loss=avg[0],coord=avg[1],grad=norm,elapsed=round(time.monotonic()-clock,1),peak=round(torch.cuda.max_memory_allocated()/2**20))
                dump(folder/'state.json',state)
                print('TRAIN',state,flush=True)
            if (step==1 or step%20==0) and not a.smoke:
                ck=dict(config=cfg,step=step,adapters=net.adapters())
                save(last,dict(**ck,optimizer=opt.state_dict()))
                if step%400==0:
                    save(folder/f'e{e}.pt',ck)
                del ck
    print('COMPLETE',step,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--edge',type=int,default=1536)
    ap.add_argument('--sensor',type=int,default=640)
    ap.add_argument('--epochs',type=int,default=6)
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--resume',action='store_true')
    train(ap.parse_args())
