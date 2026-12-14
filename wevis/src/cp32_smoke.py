"""Probe the real image-to-adapter gradient path without touching the held-out set."""
import argparse,time,gc
from cp32_lora import Grounder,processor,torch,load_model,target,fetch,cachepath,cfg
from cp32_inputs import split,prepare,text
from cp32_cache import encode


def check(device):
    torch.manual_seed(3201);torch.set_num_threads(5);start=time.time()
    meta,tr,va=split();name=sorted(tr)[0];proc=processor()
    loaded=load_model().model;del loaded.language_model;loaded.visual.to(device)
    batch=prepare(proc,meta[name]['name'],edge=1280,sensor=512)
    cache=encode(loaded,batch,device);del loaded;gc.collect()
    print('RGB/IR/D',name,cache['visual'].shape,'seconds',time.time()-start,flush=True)
    net=Grounder(proc,device=device,checkpoint=True);net.train()
    if device=='cpu':
        # Do full language computations in FP32 on CPUs without native BF16.
        net.mm.language_model.float();net.proj=net.proj.float()
        def cast_input(layer,inputs,kwargs):kwargs['inputs_embeds']=kwargs['inputs_embeds'].float()
        net.mm.language_model.register_forward_pre_hook(cast_input,with_kwargs=True)
    answer=target(name);loss,terms=net.loss(cache,answer)
    print('loss',loss.item(),terms.tolist(),'seconds',time.time()-start,flush=True)
    loss.backward();norm=torch.nn.utils.clip_grad_norm_(net.base_trainables,1.,error_if_nonfinite=True)
    by_layer=[sum(float(v.grad.abs().sum()) for v in layer.parameters() if v.requires_grad) for layer in net.mm.language_model.layers]
    assert min(by_layer)>0 and torch.isfinite(loss) and float(norm)>0
    print('finite norm',float(norm),'active layers',len(by_layer),'seconds',time.time()-start,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',choices=['cpu','cuda'],default='cpu');check(p.parse_args().device)
