"""Coordinate ablations on frozen #41 ranks, independent of rank transfer."""

import numpy as np

from cp20_relstd_cross import overlap
from cp20_ranktransfer import OUT, area, context, dashboard, map_on, read_trace, save
from cp20_area_rerank import rerank_area
from metrics import _average_precision, _match, _rows


def mutual(groups):
    """Only unused detector votes. Reject ties and ambiguous geometry."""
    vlm = {i: g["sources"]["vlm"] for i, g in enumerate(groups[:100]) if set(g["sources"]) == {"vlm"}}
    det = {
        (j, k): r
        for j, g in enumerate(groups)
        if "vlm" not in g["sources"]
        for k, r in g["sources"].items()
    }
    edges = [(overlap(v, d), i, j) for i, v in vlm.items() for j, d in det.items() if v[0] == d[0]]
    output = {}
    for score, i, j in edges:
        if not 0.45 <= score < 0.70:
            continue
        if any(s >= score and ((a == i and b != j) or (a != i and b == j)) for s, a, b in edges):
            continue
        v, d = vlm[i], det[j]
        if all(
            abs(v[t] - d[t]) <= 0.25 * min(v[t + 2], d[t + 2]) and 2 / 3 <= v[t + 2] / d[t + 2] <= 1.5
            for t in (1, 2)
        ):
            output[i] = d[1:5]
    return output


def consensus(groups):
    result = {}
    for i, g in enumerate(groups[:100]):
        votes = g["sources"]
        if "vlm" in votes and len(votes) > 1:
            det = [(r[1:5], r[5] * (1 if k == "tm" else 0.5)) for k, r in votes.items() if k != "vlm"]
            boxes, weights = zip(*det)
            result[i] = np.average(boxes, weights=weights, axis=0).tolist()
    return result


def refine(groups, targets, eta):
    rows = []
    for i, g in enumerate(groups[:100]):
        r = g["fused"]
        box = r[1:5]
        if i in targets:
            v = g["sources"]["vlm"]
            box = [(1 - eta) * x + eta * y for x, y in zip(v[1:5], targets[i], strict=True)]
        rows.append([r[0], *box, r[5] * area(r, 0.05)])
    return sorted(rows, key=lambda r: -r[5])


def high_iou(pred, gt, m):
    for c in (0, 4, 6, 8):
        if not m["per_class"][c]:
            continue
        events = []
        for n in sorted(pred):
            d = _rows([r for r in pred[n] if r[0] == c], 6)
            labels = _rows([r for r in gt[n] if r[0] == c], 5)
            events.extend(zip(d[:, 5], _match(d, labels)))
        hits = np.array([v for _, v in sorted(events, key=lambda t: -t[0])], bool).reshape(-1, 10)
        entry = m["per_class"][c]
        ap = _average_precision(hits, entry["gt"])
        assert entry["ap75"] == ap[5]
        entry.update(ap85=float(ap[7]), ap90=float(ap[8]))


def evaluate_b(split):
    _, _, sizes, gt = context()
    trace = read_trace(split)
    ids = sorted(trace)
    base = {n: [g["fused"] for g in trace[n][:100]] for n in ids}
    ref = rerank_area(base, 0.05)
    dense = [n for n in ids if len(gt[n]) >= 10]

    def measure(p, count):
        assert all([(r[0], r[5]) for r in p[n]] == [(r[0], r[5]) for r in ref[n]] for n in ids)
        m = dashboard(p, gt, sizes["Train2000"])
        high_iou(p, gt, m)
        m.update(adjusted=count, dense_images=len(dense), dense50=map_on(p, gt, dense)["map50"])
        return m

    results = {"41": measure(ref, 0)}
    for label, fn in (("B1", consensus), ("B2", mutual)):
        targets = {n: fn(trace[n]) for n in ids}
        for eta in (0.25, 0.50, 0.75):
            p = {n: refine(trace[n], targets[n], eta) for n in ids}
            key = f"{label}-{eta}"
            m = measure(p, sum(map(len, targets.values())))
            results[key] = m
            print(
                split,
                key,
                m["adjusted"],
                *(round(m[k] * 100, 4) for k in ("map50_95", "map75", "dense50")),
            )
    save(OUT / f"{split}-B.json", results)


if __name__ == "__main__":
    for split in ("400", "77", "29"):
        evaluate_b(split)
