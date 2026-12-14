"""Cache H2 high-resolution object queries, aligned to Fold 0 training GT only."""
from pathlib import Path
import time
import torch
import numpy as np
from cp22_data import BUILD, CACHE, SPLIT, sha, dump
from cp30_data import Data
from cp30_h2 import create, Hybrid
from cp45_panels import H2, read
from train_cp22 import atomic_save

ROOT = BUILD/'cp65-teacher-f0-v1'
SOURCE = H2/'e19.pt'
SIZE = (832, 1408)


def config():
    return dict(split=sha(SPLIT), init=sha(SOURCE), fit=sha(CACHE/'fit.json'),
                source=sha(Path(__file__)), size=list(SIZE))


def load():
    s = torch.load(SOURCE, weights_only=True, map_location='cpu')
    cfg = s['config']
    assert cfg == read(H2/'config.json') and cfg['split_sha'] == sha(SPLIT)
    assert s['epoch'] == 19 and cfg['fold'] == 0 and not cfg['rgb']
    core, loss = create('l', pretrain=False, queries=cfg['queries'], dn=cfg['dn'])
    model = Hybrid(core, True)
    model.load_state_dict(s['net'], strict=True)
    return model.to(device='cuda', memory_format=torch.channels_last), loss.cuda()


def tap(model, store):
    dec = model.net.decoder
    assert dec.eval_idx == len(dec.dec_score_head)-1
    return dec.dec_score_head[dec.eval_idx].register_forward_pre_hook(lambda _, x: store.append(x[0]))


def targets(data, ids, flip):
    rows = [torch.as_tensor(data.labels[n], device='cuda', dtype=torch.float32) for n in ids]
    if flip:
        for r in rows:
            r[:,1] = 1-r[:,1]
    return [dict(labels=r[:,0].long(), boxes=r[:,1:]) for r in rows]


def aligned_iou(a, b):
    x, w = a.chunk(2, -1)
    y, h = b.chunk(2, -1)
    inter = (torch.minimum(x+w*.5, y+h*.5)-torch.maximum(x-w*.5, y-h*.5)).clamp_min(0).prod(-1)
    return inter/(w.prod(-1)+h.prod(-1)-inter).clamp_min(1e-9)


@torch.no_grad()
def run():
    torch.set_num_threads(3)
    ROOT.mkdir(exist_ok=True)
    cfg = config()
    if (ROOT/'config.json').exists():
        assert read(ROOT/'config.json') == cfg
    else:
        dump(ROOT/'config.json', cfg)
    data = Data()
    assert not set(data.va) & set(data.tr) and len(data.tr) == 1600
    model, criterion = load()
    model.eval().requires_grad_(False)
    store = []
    hook = tap(model, store)
    for flip in (False, True):
        path = ROOT/f'view{int(flip)}.pt'
        if path.is_file():
            assert torch.load(path, map_location='cpu', weights_only=True)['config'] == cfg
            continue
        saved = {}
        start = time.monotonic()
        for ids, pixels, _ in data.batches(data.tr, 4, *SIZE, flip=flip):
            g = targets(data, ids, flip)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                z = model(pixels)
            assert len(store) == 1
            feat = store.pop().float()
            indices = criterion.matcher(z, g)['indices']
            for j, (n, (q, t)) in enumerate(zip(ids, indices, strict=True)):
                assert len(q) == len(g[j]['labels'])
                idx = q[t.argsort()]
                logits = z['pred_logits'][j, idx].float()
                box = z['pred_boxes'][j, idx].float()
                prob = logits.sigmoid().gather(1, g[j]['labels'][:, None])
                iou = aligned_iou(box, g[j]['boxes'])[:, None]
                record = torch.cat([iou, prob, box, logits, feat[j, idx]], dim=1)
                saved[n] = record.cpu()
            if len(saved) == 4 or len(saved)%100 == 0:
                secs = time.monotonic()-start
                state = dict(flip=flip, images=len(saved), seconds=secs, ips=len(saved)/secs,
                             peak=round(torch.cuda.max_memory_allocated()/2**20))
                dump(ROOT/'state.json', state)
                print('teacher', int(flip), len(saved), round(secs,1), state['peak'], flush=True)
        merged = torch.cat(list(saved.values()))
        assert set(saved) == set(data.tr) and torch.isfinite(merged).all() and len(merged) == 11536
        ok = (merged[:,0] >= .60) & (merged[:,1] >= .25)
        print('accepted', int(ok.sum()), '/', len(ok), 'shape', merged.shape, flush=True)
        atomic_save(path, dict(config=cfg, view=int(flip), records=saved))
    hook.remove()
    data.close()
    dump(ROOT/'complete.json', cfg)


if __name__ == '__main__':
    run()
