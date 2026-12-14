"""CP64. Train two pretrained encoders jointly and audit sensor contribution on held-out scenes."""
import argparse,copy,math,time,random
from pathlib import Path
import numpy as np
import torch
from cp22_data import BUILD,SPLIT,dump,sha
from cp30_data import Data
from cp64_dual import Dual,base,HASHES,predict,decode
from train_cp30 import smooth,atomic_save
from train_cp63 import references,assess
from pool_metrics import map_on


def optim(model):
    groups={}
    for name,p in model.named_parameters():
        if not p.requires_grad:continue
        if name.startswith('net.backbone.dinov3.'):lr=6e-6
        elif name.startswith('aux.'):lr=1.6e-5
        elif name.startswith('fuse.'):lr=.00045
        elif 'score_head' in name or 'denoising_class_embed' in name:lr=.00025
        else:lr=.000075
        groups.setdefault((lr,.000125 if p.ndim>1 else 0.),[]).append(p)
    return torch.optim.AdamW([dict(params=ps,lr=lr,base=lr,weight_decay=wd) for (lr,wd),ps in groups.items()],fused=True)


@torch.inference_mode()
def ablate(net,batches,g,ids):
    raw={};net.eval()
    for names,x,_ in batches:
        with torch.autocast('cuda',dtype=torch.bfloat16):p=net(x,rgb_only=True)
        raw.update(zip(names,decode(p),strict=True))
    return map_on(raw,g,ids)['map50_95']


def train(a):
    torch.manual_seed(a.seed);torch.set_num_threads(3);torch.set_float32_matmul_precision('high')
    random.seed(a.seed);np.random.seed(a.seed)
    d=BUILD/a.name;d.mkdir(exist_ok=a.resume)
    assert 1728%(a.batch*a.accum)==0 and a.width%32==a.height%32==0
    cfg={k:v for k,v in vars(a).items() if k!='resume'};cfg.update(split=sha(SPLIT),weights=HASHES,
        sources={n:sha(Path(__file__).with_name(n+'.py')) for n in ['cp64_dual','train_cp64','cp30_data','train_cp63']})
    data=Data();g={n:data.gt[n].astype(float) for n in data.va};refs=references(g)
    core,lossfn=base();lossfn.cuda();net=Dual(core).to(device='cuda',memory_format=torch.channels_last)
    ema=copy.deepcopy(net).requires_grad_(False).eval();opt=optim(net)
    best=-1.;winner=0;first=1;best_gain=-1.;gain_ep=0;total=1728//(a.batch*a.accum)
    if a.resume:
        s=torch.load(d/'last.pt',map_location='cpu',weights_only=True);assert s['config']==cfg
        net.load_state_dict(s['train']);ema.load_state_dict(s['net']);opt.load_state_dict(s['opt'])
        best,winner,best_gain,gain_ep=s['selection'];first=s['epoch']+1;del s
    else:dump(d/'config.json',cfg)
    print('trainable',sum(p.numel() for p in net.parameters() if p.requires_grad),'steps/epoch',total,flush=True)
    for e in range(first,a.epochs+1):
        net.train();ema.eval();stamp=time.time();seed=a.seed+e*314
        torch.manual_seed(seed);random.seed(seed);np.random.seed(seed);opt.zero_grad(set_to_none=True)
        ids=data.epoch(seed,128);avg=torch.zeros(2,device='cuda');strong=e<=a.epochs-4
        for t,(_,x,y) in enumerate(data.batches(ids,a.batch,a.height,a.width,seed,crop=.52 if strong else .17),1):
            with torch.autocast('cuda',dtype=torch.bfloat16):pred=net(x,y,1. if strong else .3)
            loss=sum(lossfn(pred,y,epoch=e-1).values())/a.accum;loss.backward();avg[0]+=loss.detach()
            del pred,loss
            if t%a.accum:continue
            i=t//a.accum;step=(e-1)*total+i
            avg[1]+=torch.nn.utils.clip_grad_norm_(net.parameters(),4.,error_if_nonfinite=True)
            progress=max(0,(step/(total*a.epochs)-.18)/.82)
            rate=(.12+.88*.5*(1+math.cos(math.pi*progress)))*min(.09+.91*step/160,1.)
            for group in opt.param_groups:group['lr']=group['base']*rate
            opt.step();opt.zero_grad(set_to_none=True);smooth(ema,net,step)
            if i in (1,5,total) or i%10==0:
                lossmean,grad=(avg/i).tolist();sec=time.time()-stamp
                rec=dict(epoch=e,update=i,total=total,seconds=sec,ips=i*a.batch*a.accum/sec,peak_mib=round(torch.cuda.max_memory_allocated()/1048576),loss=lossmean,grad=grad,phase='training')
                dump(d/'state.json',rec);print('train',e,i,total,round(lossmean,3),round(sec,2),rec['peak_mib'],flush=True)
        assert i==total
        dump(d/'state.json',dict(rec,phase='validating'))
        batches=lambda:data.batches(data.va,a.batch,a.height,a.width)
        p=predict(ema,batches());m=assess(p,g,refs);ap=m['map50_95'];m.update(epoch=e)
        if e in (1,3,6,10,14,a.epochs):
            m['rgb_only']=ablate(ema,batches(),g,data.va);m['sensor_delta']=ap-m['rgb_only']
        # A gain on a single rare label must not unlock a long extension.
        c=m['combined'];two,three=[c[t+'-cp55'] for t in ['two400','three53']]
        gain=min(two['delta'],two['common'],three['common'])
        if ap>best:best=ap;winner=e
        if gain>best_gain:best_gain=gain;gain_ep=e
        state=dict(net=ema.state_dict(),epoch=e,config=cfg,selection=[best,winner,best_gain,gain_ep])
        if winner==e:atomic_save(d/'best.pt',state)
        if gain_ep==e:atomic_save(d/'best-gain.pt',state)
        atomic_save(d/'last.pt',dict(**state,train=net.state_dict(),opt=opt.state_dict()))
        m['time']=time.time()-stamp;dump(d/f'val{e}.json',p);dump(d/f'metrics{e}.json',m)
        reason=''
        if e>=4 and best<.34 and best_gain<0:reason='weak transfer'
        elif e>=7 and best<.435 and best_gain<.001:reason='weak solo and no consistent gain'
        elif e>=10 and best_gain<-.003 and best<.50:reason='below paired control'
        elif e>=10 and e-max(winner,gain_ep)>=5:reason='plateau'
        phase='stopped' if reason else ('done' if e==a.epochs else 'saved')
        dump(d/'state.json',dict(rec,phase=phase,reason=reason,best=best,best_epoch=winner,best_gain=best_gain))
        print('VAL',e,ap,two['delta'],three['delta'],m.get('sensor_delta'),m['time'],phase,reason,flush=True)
        if reason:break
    data.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',default='cp64-dual-f0-v1');p.add_argument('--seed',type=int,default=6409)
    p.add_argument('--batch',type=int,default=4);p.add_argument('--accum',type=int,default=2);p.add_argument('--epochs',type=int,default=18)
    p.add_argument('--height',type=int,default=608);p.add_argument('--width',type=int,default=1024);p.add_argument('--resume',action='store_true');train(p.parse_args())
