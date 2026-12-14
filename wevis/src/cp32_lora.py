"""Compact, coordinate-aware WeVisOne adaptation for an 8 GiB GPU."""
from __future__ import annotations
from cp32_inputs import (torch,CLASS_NAMES,COORD,text,load_model,processor,target,BASE,BUILD,sha,SHA)
from cp32_cache import cachepath,feature_path,cfg
import math
from torch import nn
from torch.nn import functional as F


class LowRank(nn.Module):
    def __init__(self,linear,rank):
        super().__init__()
        self.linear=linear
        self.down=nn.Linear(linear.in_features,rank,bias=False)
        self.up=nn.Linear(rank,linear.out_features,bias=False)
        nn.init.kaiming_uniform_(self.down.weight,a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)

    def forward(self,x):
        z=F.linear(x,self.down.weight.to(x.dtype))
        return self.linear(x)+2.*F.linear(z,self.up.weight.to(x.dtype))


def grammar(tok):
    # Every legal answer uses four coordinate tokens per rectangle, followed
    # by a comma or end tag. Include all separators, class names and 'none'.
    v=set(range(COORD,COORD+1001))
    for body in ['none','<0><1><2><3>,<4><5><6><7>']:
        answer=', '.join(f'<ref>{c}</ref><box>{body}</box>' for c in CLASS_NAMES)+'<|im_end|>'
        v.update(tok.encode(answer,add_special_tokens=False))
    return torch.tensor(list(range(COORD,COORD+1001))+sorted(v-set(range(COORD,COORD+1001))),dtype=torch.long)


class Grounder(nn.Module):
    def __init__(self,proc,rank=16,device='cuda',checkpoint=True,first=0):
        super().__init__();self.proc=proc;self.device=device
        original=load_model()
        vocab=grammar(proc.tokenizer)
        vocab_map=torch.full((original.lm_head.weight.shape[0],),-1,dtype=torch.long)
        vocab_map[vocab]=torch.arange(len(vocab))
        self.to_local=vocab_map;self.to_native=vocab
        self.proj=original.lm_head.weight.detach().index_select(0,vocab).to(device)
        self.mm=original.model
        del self.mm.visual
        lm=self.mm.language_model
        self.embedding=lm.embed_tokens # keep 625 MB input table on the host
        lm.embed_tokens=None
        for layer in lm.layers[first:]:
            for key in ('q_proj','k_proj','v_proj','o_proj'):
                setattr(layer.self_attn,key,LowRank(getattr(layer.self_attn,key),rank))
        self.attention='sdpa'
        if str(device).startswith('cuda'):
            from cp32_attention import enable
            self.attention=enable(lm)
        if checkpoint:lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        lm.to(device);del original
        self.base_trainables=[p for p in self.parameters() if p.requires_grad]
        assert self.base_trainables and all(p.dtype==torch.float32 for p in self.base_trainables)

    def adapters(self):
        return {n:p.detach().cpu() for n,p in self.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def restore(self,state):
        params={n:p for n,p in self.named_parameters() if p.requires_grad}
        if state.keys()!=params.keys():raise ValueError('Adapter structure mismatch')
        for n,p in params.items():p.copy_(state[n])

    def prepare(self,features,answer=None,order=None):
        grid=features['grid'];visual=features['visual']
        ids,types,start=text(self.proc,grid,order,answer)
        pos,_=self.mm.get_rope_index(input_ids=ids,mm_token_type_ids=types,image_grid_thw=grid)
        im=types.bool();seq=self.embedding(ids);seq[im]=visual[0]
        assert pos.shape==(3,*ids.shape)
        args=dict(inputs_embeds=seq.to(self.device),position_ids=pos.to(self.device),visual_pos_masks=im.to(self.device),
                  deepstack_visual_embeds=list(visual[1:].to(self.device).unbind(0)))
        return args,ids[0,start:],start

    def loss(self,features,answer,order=None,smooth=.22):
        args,truth,start=self.prepare(features,answer,order)
        labels=self.to_local[truth]
        if (labels<0).any():raise ValueError(f'Unexpected answer tokens: {truth[labels<0]}')
        outputs=self.mm.language_model(**args,use_cache=False,return_dict=True)
        states=outputs.last_hidden_state[0,start-1:-1]
        logits=F.linear(states,self.proj).float()
        # Adjacent coordinate tokens represent very similar boxes. Do not
        # smooth class names, empty-class decisions or punctuation.
        y=labels.to(logits.device);coord=y<=1000
        nll=-logits.log_softmax(-1);ce=nll.gather(1,y[:,None])[:,0]
        if smooth:
            near=nll.gather(1,(y[:,None]+y.new_tensor([-2,-1,1,2])).clamp(0,1000))
            neighbor=(near*ce.new_tensor([.12,.38,.38,.12])).sum(1)
            ce=torch.where(coord,(1.-smooth)*ce+smooth*neighbor,ce)
        w=torch.where(coord,1.8,torch.where(y==self.none_id,1.,.4))
        return (ce*w).sum()/w.sum(),torch.stack([ce[coord].mean().detach(),ce[~coord].mean().detach()])

    @property
    def none_id(self):return int(self.to_local[self.proc.tokenizer.encode('none',add_special_tokens=False)[0]])


def fetch(folder,n,flip=False,test=False):
    path=feature_path(folder,n,flip,test)
    data=torch.load(path,map_location='cpu',weights_only=True)
    if data['visual'].shape!=(4,int(data['grid'].prod(1).sum())//4,2048):raise RuntimeError(str(path))
    return data
