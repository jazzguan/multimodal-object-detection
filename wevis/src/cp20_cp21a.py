"""Offline CP21a extension of A1_split. Run from wevis/src."""
from pathlib import Path
from itertools import product
import numpy as np

from cp20_area_rerank import rerank_area
from cp20_relstd import CP, TILES, quick_map
from cp20_relstd_cross import BASE, REG, STAGE, CP14, frozen, power_filter
from cp20_vlmleg_area import dashboard, cp_input
from run_cp20_cross import context, read_json, save, pack, fuse, unpack, aligned

OUT = Path("runs/cp20-cp21a")
INPUT = Path("runs/cp21a")
GRID = list(product((.5, 1., 1.5), (.5, 1.)))
REF = STAGE/"vlm_v2a_split/fold0_val400.json"


def checked(split, names):
    data = {}
    for v in ("highres", "mirror", "merged"):
        p = read_json(INPUT/split/(v+".json"))
        if p.keys() != set(names):
            raise ValueError((split, v))
        rerank_area(p, 0)
        if any(min(r[3:5]) <= 0 for rows in p.values() for r in rows):
            raise ValueError("zero extent")
        data[v] = p
    return data


class Pool:
    def __init__(self, sizes, extra, test=False):
        hist, final = [read_json(CP14/f) for f in ("val-400.json","selected.json")]
        self.recipes = [(dict(zip(hist["keys"], w, strict=True)), a, p)
                        for w,a,_,p in (o["config"] for o in hist["outer"])]
        self.recipes.append((final["weights"], final["area"], final["protect"]))
        self.sizes = sizes
        cache = "test1000.json" if test else "fold0_val.json"
        self.rows = {k:read_json(REG/k/cache) for k in [*final["weights"], *CP]}
        self.rows.update(extra)

    def predict(self, ids, fold, point=None, merged=False, *, additions=None, drop=(), fuse_fn=None):
        base, area, protect = self.recipes[fold]
        out = {n:[] for n in ids}
        for low, small in product((True,False),repeat=2):
            names = [n for n in ids if (self.sizes[n][0]<=700)==low]
            if not names:
                continue
            w = {k:v for k,v in base.items() if v and k not in TILES}
            w.update(dict.fromkeys(CP, 1. if small else 2.))
            if point:
                w.update(dict.fromkeys(["merged"] if merged else ["highres","mirror"], point[int(small)]))
            if additions:
                w.update({k: v[int(small)] for k, v in additions.items()})
            if small:
                w.update({k:v for k,v in base.items() if v and k in TILES and
                          (not low or k.endswith("_cp11_tiles"))})
            for key in drop:
                w.pop(key, None)
            src = [{n:[r for r in self.rows[k][n] if
                       (r[3]*r[4]<=area and not(protect and r[0]==8))==small] for n in names} for k in w]
            rows, ends, masks = (fuse_fn or fuse)(pack(src,names), names, list(w.values()), [1]*len(w),
                                     [0]*len(w), .65, 1., return_masks=True)
            for n,a,b in zip(names,ends,ends[1:]):
                for (c,x,y,bw,bh,s),mask in zip(rows[a:b].tolist(),masks[a:b].tolist()):
                    l,t = max(0,x-bw/2), max(0,y-bh/2)
                    u,v = min(1,x+bw/2), min(1,y+bh/2)
                    if u>l and v>t:
                        out[n].append(([int(c),(u+l)/2,(v+t)/2,u-l,v-t,s],
                                       [k for i,k in enumerate(w) if mask & (1<<i)]))
        for rr in out.values():
            rr.sort(key=lambda pair:-pair[0][5])
        return ({n:[r for r,_ in rr[:100]] for n,rr in out.items()},
                {n:[s for _,s in rr[:100]] for n,rr in out.items()})


def protected(m):
    return m["small_ap75"]>=.21 and m["360p"]>=.538 and m["light_ap"]>=.523


def choose(guard):
    # Prefer all three floors. When impossible minimize the largest shortfall.
    def rank(m):
        return (min(0.,m["small_ap75"]-.21,m["360p"]-.538,m["light_ap"]-.523),m["map50_95"])
    return max(range(len(guard)), key=lambda i:rank(guard[i]))


def select():
    folds, scenes, sizes, gt = context()
    train = sizes["Train2000"]
    extra = checked("val400", folds)
    test = checked("test1000", sizes["Test1000"])
    assert len(test["merged"])==1000
    pool = Pool(train,extra)
    groups = [[n for n in sorted(folds) if folds[n]==f] for f in range(5)]

    def fixed(point=None, merged=False):
        return {n:r for f,g in enumerate(groups) for n,r in pool.predict(g,f,point,merged)[0].items()}

    old = fixed()
    assert old == read_json(REF)
    scores = {}
    def measure(k,p):
        m = dashboard(p,gt,train)
        scores[k] = m
        print(k, *[round(m[field]*100,4) for field in
                   ("map50_95","noTri","small_ap75","360p","light_ap")], flush=True)
        return m
    assert round(measure("39",old)["map50_95"],6)==.518805
    ref = measure("42",rerank_area(old,.2))
    assert round(ref["map50_95"],6)==.533507
    measure("CP21a",extra["merged"])
    raw = [fixed(p) for p in GRID]
    for i,p in enumerate(raw+[fixed((1.,1.),True)]):
        for a in (.2,.15,.25):
            measure(f"{i}-{a}",rerank_area(p,a))
    save(OUT/"grid.json",dict(grid=GRID,merged_index=6,scores=scores))
    # Inner folds never use a CP14 recipe selected on the outer held-out scenes.
    choices, inner, oof, checks = [], [], {}, []
    for f,g in enumerate(groups):
        fit = sorted(set(folds)-set(g))
        values, guard = [], []
        for point in GRID:
            p = rerank_area(pool.predict(fit,f,point)[0],.2)
            guard.append(dashboard(p,gt,train))
            values.append([quick_map({n:p[n] for n in group},gt) for group in groups if group!=g])
        checks.append(guard)
        choice = choose(guard)
        choices.append(choice)
        inner.append(values)
        oof.update({n:raw[choice][n] for n in g})
        print(f,choice,flush=True)
    m = measure("nested",rerank_area(oof,.2))
    eligible = [i for i in range(len(GRID)) if protected(scores[f"{i}-0.2"])]
    best = max(eligible, key=lambda i:scores[f"{i}-0.2"]["map50_95"])
    wins = [c for c in range(11) if m["per_class"][c]["ap"]>ref["per_class"][c]["ap"]]
    save(OUT/"selection.json",dict(choices=choices,inner=inner,checks=checks,grid=GRID,index=best,point=GRID[best],
         nested=m,wins=wins,protected=protected(m),folds=folds,scenes=scenes))
    save(OUT/"nested.json",oof)
    save(OUT/"raw.json",raw[best])


if __name__=="__main__":
    OUT.mkdir(exist_ok=True,parents=True)
    select()
