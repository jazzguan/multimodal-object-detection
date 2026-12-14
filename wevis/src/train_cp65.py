"""CP65: paired H2 fine-tuning with and without high-resolution object distillation."""
import argparse
import copy
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from cp65_teacher import ROOT, config, load, targets, aligned_iou, Data, BUILD, read, dump, sha
from cp30_h2 import decode
from cp45_panels import H2, truth
from train_cp22 import atomic_save
from train_cp63 import assess, references

RUN = BUILD/'cp65-kd-f0-v1'
ARMS = ('control', 'student')
SEED = 6517
EPOCHS = 3
BATCH = 4


@torch.no_grad()
def encode(base, pixels, train):
    x = pixels.permute(0,3,1,2).float()/255.
    valid = (x[:,4:5] > 0).float()
    x = (x-base.m)/base.s
    if train:
        def rand(c):
            return torch.rand(len(x),c,1,1,device=x.device)-.5
        x = x*(1+.26*rand(1)+.09*rand(5))+.40*rand(1)+.10*rand(5)
        keep = rand(2) > -.40
        x[:,3:] *= keep
        valid *= keep[:,1:]
    rgb = x[:,:3].contiguous(memory_format=torch.channels_last)
    aux = torch.cat([x[:,3:],valid],1).contiguous(memory_format=torch.channels_last)
    return base.net.encoder(base.sensor(aux,base.net.backbone(rgb)))


def distill(out, feat, gt, pairs, records):
    # Align via the same ground-truth instance, not via an arbitrary query index.
    idx = torch.cat([q[t.argsort()] for q,t in pairs]).to('cuda')
    counts = [len(g['labels']) for g in gt]
    assert len(idx) == sum(counts) == len(records)
    batch = torch.arange(len(gt), device='cuda').repeat_interleave(torch.tensor(counts,device='cuda'),output_size=len(idx))
    student_box = out['pred_boxes'][batch,idx].float()
    logits = out['pred_logits'][batch,idx].float()
    query = feat[:,-out['pred_logits'].shape[1]:][batch,idx].float()
    boxes = torch.cat([g['boxes'] for g in gt])
    tiou, conf = records[:,:2].unbind(1)
    reliable = (tiou >= .60) & (conf >= .25)
    small = boxes[:,2:].prod(1) < .003
    quality = aligned_iou(student_box.detach(),boxes)
    weight = reliable.float()*tiou*conf.sqrt()*(1+small.float())
    loc = (tiou > quality+.025).float()
    # Only transfer teacher geometry that is closer to the annotation than the student's.
    scale = boxes[:,2:].repeat(1,2).clamp_min(.012)
    geom = F.smooth_l1_loss((student_box-records[:,2:6])/scale, torch.zeros_like(student_box), beta=.12, reduction='none').sum(1)
    semantic = 1-F.cosine_similarity(query,records[:,18:],dim=1)
    # Independent sigmoid heads: temperature-scaled Bernoulli KL over all 12 classes.
    temp = 1.6
    teacher = records[:,6:18]/temp
    target = teacher.sigmoid()
    bce = lambda v: F.binary_cross_entropy_with_logits(v,target,reduction='none')
    soft = (bce(logits/temp)-bce(teacher)).sum(1)*temp**2
    terms = 2.5*semantic + .50*soft + 1.5*loc*geom
    return (terms*weight).sum()/weight.sum().clamp_min(1.), reliable.sum(), (loc*reliable).sum()


class Arm:
    def __init__(self, base):
        self.net = copy.deepcopy(base.net.decoder)
        self.ema = copy.deepcopy(self.net).eval().requires_grad_(False)
        self.opt = torch.optim.AdamW([p for p in self.net.parameters() if p.requires_grad],lr=2e-5,weight_decay=.000125,fused=True)
        self.params = [p.detach() for p in self.net.parameters() if p.is_floating_point()]
        self.avg = [p for p in self.ema.parameters() if p.is_floating_point()]
        self.query = []
        head = self.net.dec_score_head[self.net.eval_idx]
        self.hook = head.register_forward_pre_hook(lambda _, x: self.query.append(x[0]))

    def update(self, features, gt, criterion, records, step, seed):
        self.net.train()
        for m in self.net.modules():
            if isinstance(m,torch.nn.modules.batchnorm._BatchNorm):
                m.eval()
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)
        self.opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            out = self.net(list(features),gt)
        assert len(self.query) == 1
        feat = self.query.pop()
        pairs = []
        def collect(_, args, r):
            if not pairs:
                pairs.extend(r['indices'])
        hook = criterion.matcher.register_forward_hook(collect)
        try:
            detection = sum(criterion(out,gt).values())
        finally:
            hook.remove()
        if records is None:
            kd = valid = better = detection.new_zeros(())
        else:
            kd,valid,better = distill(out,feat,gt,pairs,records)
        (detection+kd).backward()
        grad = torch.nn.utils.clip_grad_norm_(self.net.parameters(),3.,error_if_nonfinite=True)
        rate = min(1.,.15+step/50)*(.15+.85*.5*(1+math.cos(math.pi*step/(EPOCHS*1600/BATCH))))
        self.opt.param_groups[0]['lr'] = 2e-5*rate
        self.opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(self.avg,self.params,max(.025,2/(step+1)))
        return torch.stack([detection.detach(),kd.detach(),valid,better,grad])

    def checkpoint(self):
        return dict(net=self.net.state_dict(),ema=self.ema.state_dict(),opt=self.opt.state_dict())

    def restore(self, state):
        self.net.load_state_dict(state['net'])
        self.ema.load_state_dict(state['ema'])
        self.opt.load_state_dict(state['opt'])


@torch.no_grad()
def evaluate(base, arms, data, refs, g, d, e):
    pred = {k:{} for k in arms}
    for names,pixels,_ in data.batches(data.va,BATCH,704,1152):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            feat = encode(base,pixels,False)
            for k,arm in arms.items():
                pred[k].update(zip(names,decode(arm.ema(list(feat))),strict=True))
    result = {}
    for k,p in pred.items():
        result[k] = assess(p,g,refs)
        dump(d/f'{k}-e{e}.json',p)
    return result


def compare(results):
    c,s = (results[k] for k in ARMS)
    delta = {k:s[k]-c[k] for k in ['map50_95','map50','map75']}
    for tag in ('two400','three53'):
        a,b = (m['combined'][tag+'-cp55'] for m in (c,s))
        delta[tag] = {i:b[i]-a[i] for i in ('ap','common')}
    return delta


def run(resume=False, smoke=False):
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision('high')
    cfg = config()
    if not smoke:
        assert cfg == read(ROOT/'complete.json')
    data = Data()
    cache = []
    for flip in range(1 if smoke else 2):
        view = torch.load(ROOT/f'view{flip}.pt',map_location='cpu',weights_only=True)
        assert cfg == view['config'] and view['view'] == flip and set(view['records']) == set(data.tr)
        cache.append(view['records'])
    cfg.update(epochs=EPOCHS,seed=SEED,batch=BATCH,train=sha(Path(__file__)))
    base,criterion = load()
    base.eval()
    arms = {k:Arm(base) for k in ARMS}
    base.requires_grad_(False)
    if smoke:
        ids = sorted(data.tr,key=lambda n:-len(data.labels[n]))[:BATCH]
        _,pixels,_ = next(data.batches(ids,BATCH,704,1152))
        with torch.no_grad(), torch.autocast('cuda',dtype=torch.bfloat16):
            direct = base(pixels)
            feat = encode(base,pixels,False)
            for arm in arms.values():
                output = arm.ema(list(feat))
                assert all(torch.equal(output[key],direct[key]) for key in ['pred_boxes','pred_logits'])
        print('PASS: starting networks reproduce both H2 outputs exactly',flush=True)
    else:
        ids = data.tr.copy()
        RUN.mkdir(exist_ok=resume)
        if not resume:
            dump(RUN/'config.json',cfg)
        g = truth()
        refs = references(g)
        baseline = assess(read(H2/'val19.json'),g,refs)
        dump(RUN/'baseline.json',baseline)
    first = 1
    if resume:
        assert not smoke and read(RUN/'config.json') == cfg
        ck = torch.load(RUN/'last.pt',map_location='cpu',weights_only=True)
        assert ck['config'] == cfg
        for k,v in arms.items():
            v.restore(ck[k])
        first = ck['epoch']+1
        del ck
    for e in range(first,EPOCHS+1):
        start = time.monotonic()
        rng = random.Random(SEED+e)
        if not smoke:
            ids = data.tr.copy()
            rng.shuffle(ids)
        flips = [0] if smoke else [0,1]*(len(ids)//BATCH//2)
        rng.shuffle(flips)
        tracker = torch.zeros((2,5),device='cuda')
        for j,(names,pixels,_) in enumerate(data.batches(ids,BATCH,704,1152),1):
            flip = flips[j-1]
            if flip:
                pixels = pixels.flip(2)
            gt = targets(data,names,flip)
            records = torch.cat([cache[flip][n] for n in names]).cuda()
            step = (e-1)*len(flips)+j
            seed = SEED+step*3
            torch.manual_seed(seed)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                feats = encode(base,pixels,True)
            stats = torch.stack([arms[k].update(feats,gt,criterion,records if k=='student' else None,step,seed+1) for k in ARMS])
            tracker += stats
            if step == 1:
                assert torch.allclose(stats[0,0],stats[1,0],rtol=1e-5) and stats[1,1] > 0, stats
                assert all(p.grad is None for p in base.parameters())
                assert any(not torch.equal(x,y) for x,y in zip(arms['control'].params,arms['student'].params))
            if j == 1 or j%20 == 0 or j == len(flips):
                secs = time.monotonic()-start
                rows = tracker.tolist()
                state = dict(epoch=e,update=j,total=len(flips),seconds=secs,ips=j*BATCH/secs,
                             peak_mib=round(torch.cuda.max_memory_allocated()/2**20), phase='training',
                             control=rows[0][0]/j,student=rows[1][0]/j,kd=rows[1][1]/j,
                             valid=int(rows[1][2]),better=int(rows[1][3]))
                print('TRAIN',state,flush=True)
                if smoke:
                    data.close()
                    return
                dump(RUN/'state.json',state)
        dump(RUN/'state.json',dict(state,phase='validating'))
        results = evaluate(base,arms,data,refs,g,RUN,e)
        delta = compare(results)
        for k,arm in arms.items():
            atomic_save(RUN/f'{k}-e{e}.pt',dict(config=cfg,epoch=e,decoder=arm.ema.state_dict()))
        atomic_save(RUN/'last.pt',dict(config=cfg,epoch=e,**{k:v.checkpoint() for k,v in arms.items()}))
        metrics = dict(epoch=e,results=results,delta=delta,time=time.monotonic()-start)
        dump(RUN/f'metrics{e}.json',metrics)
        phase = 'done' if e==EPOCHS else 'saved'
        dump(RUN/'state.json',dict(state,phase=phase))
        print('VAL',e,delta,metrics['time'],flush=True)
    data.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument('--resume',action='store_true')
    flags.add_argument('--smoke',action='store_true')
    args = parser.parse_args()
    run(**vars(args))
