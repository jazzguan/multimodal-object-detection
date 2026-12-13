"""All AP values use the repository's 101-point metric, in fractional units."""
from collections import defaultdict

import numpy as np

from cp2_size_metrics import match_area
from metrics import _average_precision, _match, _rows, evaluate_map


def map_on(boxes, targets, names):
    return evaluate_map([boxes[n] for n in names], [targets[n] for n in names])


def small_ap75(boxes, targets, sizes):
    counts = np.zeros(12, dtype=int)
    events = defaultdict(list)
    for n, rows in boxes.items():
        det = _rows(sorted(rows, key=lambda r: -r[5])[:100], 6)
        gt = _rows(targets[n], 5)
        for c in np.union1d(det[:, 0], gt[:, 0]).astype(int):
            selected = det[det[:, 0] == c]
            count, hits, keep = match_area(selected, gt[gt[:, 0] == c], np.prod(sizes[n]), inclusive=True)
            counts[c] += count
            events[c].extend(zip(selected[keep[:,5],5], hits[keep[:,5],5]))
    values = []
    for c in np.flatnonzero(counts):
        ranked = sorted(events[c], key=lambda e: -e[0])
        hits = np.array([e[1] for e in ranked], dtype=bool)
        values.append(_average_precision(np.tile(hits[:,None], (1,10)), counts[c])[5])
    return float(np.mean(values)) if values else None


def dashboard(boxes, targets, sizes):
    names = sorted(boxes)
    result = map_on(boxes, targets, names)
    classes = result["per_class"]
    common = [v["ap"] for k,v in classes.items() if k not in (1,7,11)]
    result["common9"] = float(np.mean(common)) if common else None
    count = sum(v["gt"] for v in classes.values())
    result["gt_weighted"] = sum(v["gt"]*v["ap"] for v in classes.values())/count if count else None
    result["light_ap"] = classes.get(8, {}).get("ap")
    result["sign_ap75"] = classes.get(4, {}).get("ap75")
    result["small_ap75"] = small_ap75(boxes, targets, sizes)
    result["per_class"] = {c: classes.get(c) for c in range(12)}
    for low, label in ((True,"360p"), (False,"1080p")):
        subset = [n for n in names if (sizes[n][0] <= 700) == low]
        result[label] = map_on(boxes, targets, subset)["map50_95"] if subset else None
    return result


def bootstrap(boxes, targets, scenes, repetitions=1000, *, return_draws=False, per_class=False):
    """Match once per image. Resample whole scenes and preserve canonical tie order."""
    names = sorted(boxes)
    groups = {g:i for i,g in enumerate(sorted({scenes[n] for n in names}))}
    counts = np.zeros((len(groups),12), dtype=int)
    events = defaultdict(list)
    for image_index, n in enumerate(names):
        g = groups[scenes[n]]
        det = _rows(sorted(boxes[n], key=lambda r: -r[5])[:100], 6)
        gt = _rows(targets[n], 5)
        counts[g] += np.bincount(gt[:,0].astype(int), minlength=12)
        for c in np.unique(det[:,0]).astype(int):
            rows = det[det[:,0] == c]
            events[c].append((rows[:,5], _match(rows, gt[gt[:,0] == c]), np.full(len(rows), g),
                              np.full(len(rows), image_index)))
    ranked = {}
    for c, entries in events.items():
        scores, hits, group, image = map(np.concatenate, zip(*entries))
        order = np.argsort(-scores, kind="stable")
        scores, image = scores[order], image[order]
        boundaries = np.flatnonzero((np.diff(scores) != 0) | (np.diff(image) != 0)) + 1
        edges = np.r_[0, boundaries, len(order)]
        ties = [(a,b) for a,b in zip(edges,edges[1:]) if b-a > 1]
        ranked[c] = hits[order], group[order], ties
    rng = np.random.default_rng(20)
    draws = []
    for _ in range(repetitions):
        freq = np.bincount(rng.integers(len(groups), size=len(groups)), minlength=len(groups))
        total = freq @ counts
        ap = []
        for c in np.flatnonzero(total):
            if c in ranked:
                hits, group, ties = ranked[c]
                repeats = freq[group]
                expanded = np.repeat(hits, repeats, axis=0)
                if ties:
                    offsets = np.r_[0, repeats.cumsum()]
                    for a,b in ties:
                        if repeats[a] > 1:
                            expanded[offsets[a]:offsets[b]] = np.tile(hits[a:b], (repeats[a],1))
                ap.append(_average_precision(expanded, total[c]).mean())
            else:
                ap.append(0.)
        if per_class:
            row = np.full(12, np.nan)
            row[total > 0] = ap
            draws.append(row)
        else:
            draws.append(np.mean(ap) if ap else 0.)
    return draws if return_draws or per_class else np.percentile(draws, [2.5,97.5]).tolist()
