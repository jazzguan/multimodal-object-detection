"""CPU-only coverage-aware WBF and validation-fitted score alignment."""
from collections import defaultdict

import numpy as np


def quantile_map(source, reference):
    """Empirical midpoint ranks, tie preserving and monotone."""
    if not source or not reference:
        return None
    values, counts = np.unique(source, return_counts=True)
    ranks = (counts.cumsum() - (counts+1)/2) / max(1, len(source)-1)
    if len(source) == 1:
        ranks[:] = .5
    return values, np.quantile(reference, ranks)


def covers(meta, area, low):
    gate = meta.get("area_gate_norm")
    return not (low and meta.get("skip_lowres")) and (gate is None or gate[0] <= area <= gate[1])


def overlap(a, b):
    x, y, w, h = a
    u, v, p, q = b
    dx = max(0, min(x+w/2, u+p/2)-max(x-w/2, u-p/2))
    dy = max(0, min(y+h/2, v+q/2)-max(y-h/2, v-q/2))
    inter = dx*dy
    return inter/(w*h+p*q-inter)


def flat(sources, low, threshold):
    # Each source supplies rows, score weight, coordinate multiplier and a
    # coverage predicate. Coverage is evaluated again at the merged scale.
    ranked = defaultdict(list)
    for i, (rows, weight, mult, eligible) in enumerate(sources):
        for cls, x, y, w, h, score in rows:
            if eligible(w*h, low):
                ranked[int(cls)].append((weight*score, i, mult, [x, y, w, h]))
    result = []
    for cls, items in ranked.items():
        clusters = []
        for mass, i, mult, coords in sorted(items, key=lambda item: -item[0]):
            best = None
            high = threshold
            for group in clusters:
                if i not in group["members"]:
                    iou = overlap(coords, group["box"])
                    if iou >= high:
                        high, best = iou, group
            if best is None:
                clusters.append(dict(box=coords, mass=mass, coord_mass=mass*mult, members={i}))
                continue
            geom = mass*mult
            total = best["coord_mass"] + geom
            if total:
                best["box"] = [(a*best["coord_mass"]+b*geom)/total for a,b in zip(best["box"], coords)]
            best["coord_mass"] = total
            best["mass"] += mass
            best["members"].add(i)
        for group in clusters:
            box = group["box"]
            denominator = sum(w for i, (_, w, _, eligible) in enumerate(sources)
                              if i in group["members"] or eligible(box[2]*box[3], low))
            result.append([cls, *box, min(1., group["mass"]/denominator)])
    return sorted(result, key=lambda r: -r[5])


class Fusion:
    def __init__(self, meta, boxes, sizes, options, fit_boxes, fit_names, reference):
        self.meta, self.boxes, self.sizes, self.options = meta, boxes, sizes, options
        self.maps = {}
        if options.align:
            def scores(module):
                return [r[5] for n in fit_names for r in fit_boxes[module][n]]
            ref = scores(reference)
            for m in fit_boxes:
                if meta[m]["split_alignment"] == "tm_unaligned_29db":
                    continue
                if meta[m]["paradigm"] != meta[reference]["paradigm"]:
                    self.maps[m] = quantile_map(scores(m), ref)

    def image(self, name, config):
        opt = self.options
        low = self.sizes[name][0] <= 700
        pools = defaultdict(list)
        for module, weight in sorted(config.items()):
            meta = self.meta[module]
            rows = self.boxes[module][name]
            mapping = self.maps.get(module)
            if mapping is not None:
                rows = [[*r[:5], float(np.interp(r[5], *mapping))] for r in rows]
            family = meta["paradigm"]
            if family.startswith("vlm"):
                family = "vlm"
            pools[family].append((rows, weight, 1., lambda area, low, m=meta: covers(m, area, low)))
        top = []
        for family, sources in pools.items():
            if len(sources) == 1:
                rows, weight, _, eligible = sources[0]
                fused = [r for r in rows if eligible(r[3]*r[4], low)]
            else:
                fused = flat(sources, low, opt.iou_thr)
            det = family != "vlm"
            # Relative atom weights still matter for singleton detector/VLM pools.
            weight = (opt.w_det if det else opt.w_vlm)*sum(s[1] for s in sources)/len(sources)
            top.append((fused, weight, opt.box_det_mult if det else 1.,
                        lambda a,l,ss=sources: any(s[3](a,l) for s in ss)))
        if len(top) == 1:
            return sorted(top[0][0], key=lambda row: -row[5])[:100]
        return flat(top, low, opt.iou_thr)[:100]
