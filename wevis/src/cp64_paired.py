"""CPU follow-up for CP64. Compare one-view detectors on the same prior, Fold 0 only."""
import argparse
import time
import numpy as np
from cp22_data import BUILD, CACHE, SPLIT, dump, sha, split
from cp45_panels import H2, DEST, read, truth, arr, iou
from cp55_route import transfer
from cp30_fusion import merge
from pool_metrics import map_on, small_ap75
from cp63_supplement import matches

TAGS = ('two400', 'three53')
COMMON = (0, 2, 3, 4, 5, 6, 8, 9)


def add(prior, view):
    return merge(prior, view, weight=.25, confidence=.2, add=.18)


def metrics(p, gt, sizes):
    m = map_on(p, gt, sorted(p))
    return dict(ap=m['map50_95'], ap75=m['map75'], small75=small_ap75(p, gt, sizes),
                common=float(np.mean([m['per_class'][i]['ap'] for i in COMMON])),
                hits=matches(p, gt).tolist())


def difference(a, b):
    out = {k: a[k]-b[k] for k in ('ap', 'ap75', 'small75', 'common')}
    out['hits'] = (np.array(a['hits'])-b['hits']).tolist()
    return out


def gaps(view, prior, other, gt):
    # Top-ten coverage diagnostic only. It allows a box to overlap multiple GTs.
    levels = np.array([.50, .75, .90, .95])
    counts = np.zeros((2, len(levels)), dtype=int)
    for name in sorted(prior):
        g = gt[name]
        def overlap(rows):
            x = arr(rows)
            return (iou(x, g)*(x[:, None, 0] == g[None, :, 0])).max(0, initial=0)[:, None] >= levels
        missing = ~overlap(prior[name])
        a, b = overlap(view[name][:10]), overlap(other[name][:10])
        counts[0] += (missing & a & ~b).sum(0)
        counts[1] += (missing & b & ~a).sum(0)
    return counts.tolist()


def evaluate(folder, watch):
    config = read(folder/'config.json')
    assert config['split'] == sha(SPLIT) == read(CACHE/'holdout.json')['split_sha256']
    gt = truth()
    assert set(gt) == set(split()[2]) and read(H2/'config.json')['fold'] == 0
    sizes = {n: r['size'] for n, r in read(CACHE/'holdout.json')['images'].items()}
    h2 = read(H2/'val19.json')
    assert set(h2) == set(gt)
    score = lambda p: metrics(p, gt, sizes)
    controls = {}
    out = dict(split=config['split'], h2_solo=score(h2), baseline={}, epochs={})
    for tag, count in zip(TAGS, (400, 53)):
        old = read(BUILD/'fold0'/f'{tag}.json')
        assert len(old) == count and set(old) <= set(gt)
        prior = transfer(old, read(DEST/f'cp37-{tag}.json'))
        controls[tag] = old, prior
        out['baseline'][tag] = dict(cp55=score(prior), old_h2=score(add(old, h2)))
    deadline = time.monotonic()+3*3600
    while True:
        state = read(folder/'state.json')
        for epoch in range(1, state['epoch']+1):
            path = folder/f'metrics{epoch}.json'
            if epoch in out['epochs'] or not path.is_file():
                continue
            m = read(path)
            view = read(folder/f'val{epoch}.json')
            assert set(view) == set(gt) and m['epoch'] == epoch
            record = dict(solo=m['map50_95'], sensor_delta=m.get('sensor_delta'))
            for tag, (old, prior) in controls.items():
                base = out['baseline'][tag]
                merged = score(add(prior, view))
                assert abs(merged['ap'] - m['combined'][tag+'-cp55']['ap']) < 1e-7
                delta = difference(merged, base['cp55'])
                paired = difference(score(add(old, view)), base['old_h2'])
                unique = gaps(view, prior, h2, gt)
                record[tag] = dict(vs_cp55=delta, vs_h2=paired, top10_unique=unique)
                print(epoch, tag, 'CP55 delta', round(delta['ap'], 6), 'hits', delta['hits'],
                      'vs H2', round(paired['ap'], 6), 'top10 only CP64 / only H2', unique, flush=True)
            out['epochs'][epoch] = record
        done = state['phase'] in ('stopped', 'done')
        out['finished'] = done
        if done:
            assert len(out['epochs']) == state['epoch']
            out['reason'] = state.get('reason', '')
        dump(folder/'paired.json', out)
        if done or not watch:
            break
        if time.monotonic() > deadline or time.time()-(folder/'state.json').stat().st_mtime > 480:
            raise RuntimeError('Check CP64 training progress before restarting paired evaluation')
        time.sleep(25)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', default='cp64-dual-f0-v1')
    parser.add_argument('--watch', action='store_true')
    args = parser.parse_args()
    evaluate(BUILD/args.name, args.watch)
