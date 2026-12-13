"""CPU-only CP14 atomic cache and resolution-aware fusion."""
import json
from pathlib import Path
from PIL import Image
from fuse_teammate import read_gt

OLD = Path(".")
RUN = Path("runs")
MODELS = ["gray", "pseudocolor", "wevis4"]
BASE = [f"{family}_{model}" for family in ("sft", "legacy") for model in MODELS]
EXTRA = ["epochs6", "bidirectional", "wevis4_whole", "wevis2_whole"]
TILES = ["gray_cp11_tiles", "wevis4_cp11_tiles", "wevis4_tiles", "wevis2_tiles"]


def load(path):
    return json.loads(path.read_bytes())


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False), encoding="utf8")


def history(cp):
    return RUN / cp


def layout(split):
    folder = OLD / "data" / ("Train2000" if split == "val" else "Test1000")
    names = sorted(x["name"] for x in load(OLD/"runs/cp6-folds/fold0/val.json")) if split == "val" else sorted(p.name for p in (folder/"visible").glob("*") if p.suffix.lower() in (".jpg",".png",".jpeg"))
    assert len(set(names)) == len(names) == (400 if split == "val" else 1000)
    sizes = []
    for n in names:
        with Image.open(folder/"visible"/n) as im:
            sizes.append(im.size)
    targets = [read_gt(folder/"labels"/(Path(n).stem+".txt")) for n in names] if split == "val" else []
    groups = {r["name"]:r["scene_group"] for r in load(OLD/"runs/cp6-folds/groups.json")["images"]}
    return names, sizes, targets, [groups[n] for n in names] if split=="val" else []


def sources(split):
    stage = "fold0" if split=="val" else "full"
    roots = {}
    for model in MODELS:
        roots["sft_"+model] = history("cp11a")/"sft"/model/split
        roots["legacy_"+model] = (OLD/"runs/cp8b"/("recall" if split=="val" else "")) if model=="gray" else OLD/"runs/cp9"/model/stage
    roots["epochs6"] = history("cp13a")/"epochs6"/stage
    roots["bidirectional"] = history("cp13b")/stage
    paths = {key:[r/v/split/"samples" for v in (["normal","reverse"] if key=="bidirectional" else ["normal","mirror","scale"])] for key,r in roots.items()}
    for model in ("wevis4","wevis2"):
        r = history("cp15a")/model/split
        paths[model+"_whole"] = [r/v/"samples" for v in ("normal","mirror","1080")]
        paths[model+"_tiles"] = [r/f"tile25-{i}"/"samples" for i in range(4)]
    for model in ("gray","wevis4"):
        paths[model+"_cp11_tiles"] = [history("cp11b")/"legacy"/model/split/"tiles/samples"]
    return paths


def fuse(rows, weights, threshold=.65, present=False, capacity=100):
    ranked = sorted(((r[5]*w, src, r) for src,(rr,w) in enumerate(zip(rows,weights,strict=True)) if w for r in rr if r[5]>0), key=lambda a:-a[0])
    clusters = [[] for _ in range(12)]
    for mass,src,r in ranked:
        c,x,y,w,h = r[:5]
        left,top,right,bottom=x-w/2,y-h/2,x+w/2,y+h/2
        best, high = None,threshold
        for obj in clusters[int(c)]:
            if src in obj[5]:
                continue
            a,b,d,e=obj[:4]
            inter=max(0,min(right,a+d/2)-max(left,a-d/2))*max(0,min(bottom,b+e/2)-max(top,b-e/2))
            iou=inter/(w*h+d*e-inter)
            if iou>=high:
                best,high=obj,iou
        if best is None:
            clusters[int(c)].append([x,y,w,h,mass,{src}])
        else:
            old=best[4]
            best[:4]=[(v*old+t*mass)/(old+mass) for v,t in zip(best[:4],r[1:5])]
            best[4]+=mass
            best[5].add(src)
    out=[]
    for cls,group in enumerate(clusters):
        for x,y,w,h,mass,ids in group:
            den=sum(weights[i] for i in ids) if present else sum(weights)
            l,t=max(0,x-w/2),max(0,y-h/2)
            r,b=min(1,x+w/2),min(1,y+h/2)
            if r>l and b>t:
                out.append([cls,(l+r)/2,(t+b)/2,r-l,b-t,min(1,mass/den)])
    return sorted(out,key=lambda r:-r[5])[:capacity]


def rows(rec):
    if rec.get("parse_error") or rec.get("finish_reason")=="length":
        raise ValueError(rec["name"])
    if "posterior" not in rec:
        return rec["predictions"]
    post=rec["posterior"]
    return [[*b[:5],p*s] for b,p,s in zip(rec["predictions"],post.get("box_presence",post["presence"]),rec["ranking_scores"],strict=True)]


def tile_view(boxes,crop,size,eps,projected):
    l,t,r,b=crop
    w,h=size
    result=[]
    for cls,x,y,bw,bh,s in boxes:
        if not projected:
            x,y,bw,bh=(l+x*(r-l))/w,(t+y*(b-t))/h,bw*(r-l)/w,bh*(b-t)/h
        if (l and (x-bw/2)*w<=l+eps*(r-l) or t and (y-bh/2)*h<=t+eps*(b-t) or r<w and (x+bw/2)*w>=r-eps*(r-l) or b<h and (y+bh/2)*h>=b-eps*(b-t)):
            continue
        result.append([cls,x,y,bw,bh,s])
    return result


def atoms(split,names,sizes,eps=.001):
    dest=RUN/"cp14a"/"atoms"/split
    result={}
    for key,paths in sources(split).items():
        file=dest/(key+(str(eps) if key in TILES else "")+".json")
        if file.exists():
            result[key]=load(file)
            continue
        boxes=[]
        for n,size in zip(names,sizes):
            records=[load(p/(n+".json")) for p in paths]
            if key.endswith("cp11_tiles"):
                views=[tile_view(rows(a["record"]),a["crop"],size,eps,False) for a in records[0]["raw_views"]]
            elif key in TILES:
                views=[tile_view(rows(a),a["crop"],size,eps,True) for a in records]
            else:
                views=[rows(a) for a in records]
            boxes.append(fuse(views,[1]*len(views),.55,key in TILES))
        result[key]=boxes
        save(file,boxes)
    save(dest/"manifest.json",dict(names=names,sources={k:list(map(str,p)) for k,p in sources(split).items()}))
    return result


def combine(atoms,sizes,weights,area=.005,skip=True,protect=True,hard=False,penalize=None):
    if penalize is None:
        penalize=hard
    output=[]
    for i,(w,h) in enumerate(sizes):
        whole=[k for k in weights if k not in TILES and weights[k]]
        tiles=[k for k in weights if k in TILES and weights[k] and not(skip and w<=700)]
        limit=96**2/(w*h) if hard else area
        # Separate the eligible population before clustering, so each denominator
        # counts exactly the sources allowed to contribute to that population.
        def eligible(r):
            return r[3]*r[4]<=limit and not(protect and r[0]==8)
        if not tiles:
            merged=fuse([atoms[k][i] for k in whole],[weights[k] for k in whole])
        else:
            large=fuse([[r for r in atoms[k][i] if not eligible(r)] for k in whole],[weights[k] for k in whole])
            keys=whole+tiles
            if penalize:
                ratio=sum(weights[k] for k in whole)/sum(weights[k] for k in keys)
                for r in large:
                    r[5]*=ratio
            small=fuse([[r for r in atoms[k][i] if eligible(r)] for k in keys],[weights[k] for k in keys])
            merged=sorted(large+small,key=lambda r:-r[5])[:100]
        output.append(merged)
    return output


def baseline(cp, names):
    return [load(history(cp)/"fused/val/samples"/(n+".json"))["predictions"] for n in names]
