"""Replay each CP14a outer-fold recipe, varying only tile coverage and view layout."""
from pathlib import Path
from register_cp16a import CP14, REG, DATA, GROUPS, VIEWS, PREFIX
from import_module import read_json, manifests
from eval_module_pool import atomic_json
from fuse_teammate import read_gt
from pool_metrics import dashboard, bootstrap
import numpy as np

from cp14_cache import TILES, combine, fuse as fuse_atoms

def split_combine(atoms, sizes, weights, area, protect):
    whole = [k for k in weights if weights[k] and k not in TILES]
    active = whole + [k for k in weights if weights[k] and k in TILES]
    result = []
    for i in range(len(sizes)):
        rows = []
        for small, keys in ((False, whole), (True, active)):
            parts = [[r for r in atoms[k][i]
                      if ((r[3]*r[4] <= area and not (protect and r[0] == 8)) == small)]
                     for k in keys]
            ws = [weights[k] * (2 if not small and k.startswith(PREFIX + "_") else 1)
                  for k in keys]
            rows.extend(fuse_atoms(parts, ws))
        result.append(sorted(rows, key=lambda r: -r[5])[:100])
    return result


def replay(split, variants):
    history = read_json(CP14/"val-400.json")
    selected = read_json(CP14/"selected.json")
    scene, sizes = manifests(DATA, GROUPS, Path("split-groups.json"))
    sizes = sizes["Train2000" if split=="val" else "Test1000"]
    cache = "fold0_val" if split=="val" else "test1000"
    atoms = {k:read_json(REG/k/(cache+".json")) for k in [*selected["weights"],PREFIX,*[PREFIX+"_"+v for v in VIEWS]]}
    names = read_json(CP14/"atoms"/split/"manifest.json")["names"]
    out = {tag:{} for tag in variants}
    for tag in variants:
        native, method = tag.split("_")
        for f in range(5 if split=="val" else 1):
            if split=="val":
                ws,area,eps,protect=history["outer"][f]["config"]
                weights=dict(zip(history["keys"],ws,strict=True))
                group=[Path(n).stem for n in names if history["fold_by_name"][n]==f]
            else:
                weights=selected["weights"].copy()
                area,eps,protect=[selected[k] for k in ("area","eps","protect")]
                group=[Path(n).stem for n in names]
            assert eps==.005
            if method=="merged":
                weights[PREFIX]=1.
            if method=="flat":
                weights.update({PREFIX+"_"+v:1/3 for v in VIEWS})
            if method in ("v2a", "split"):
                weights.update({PREFIX+"_"+v:w for v,w in zip(VIEWS,(1.,1.,0.),strict=True)})
            for low in (True,False):
                subset=[n for n in group if (sizes[n][0]<=700)==low]
                w=weights.copy()
                if low:
                    for k in w:
                        if k.endswith("_tiles") and (native=="A0" or not k.endswith("_cp11_tiles")):
                            w[k]=0
                inputs = {k:[atoms[k][n] for n in subset] for k in w if w[k]}
                dims = [sizes[n] for n in subset]
                if method == "split":
                    rows = split_combine(inputs,dims,w,area,protect)
                else:
                    rows = combine(inputs,dims,w,area=area,skip=False,protect=protect)
                out[tag].update(zip(subset,rows,strict=True))
    return out,sizes,scene

def main():
    variants=[a+"_"+b for a in ("A0","A1") for b in ("base","merged","flat")]
    boxes,sizes,scene=replay("val",variants)
    gt={n:read_gt(DATA/"Train2000/labels"/(n+".txt")).astype(np.float32).astype(float) for n in boxes[variants[0]]}
    report={}
    for tag,pred in boxes.items():
        metrics=dashboard(pred,gt,sizes)
        lo={n:r for n,r in pred.items() if sizes[n][0]<=700}
        metrics["360p_small_ap75"]=dashboard(lo,gt,sizes)["small_ap75"]
        report[tag]=metrics
        atomic_json(Path("runs/cp16a-study")/(tag+".json"),pred)
        print(tag,{k:round(metrics[k]*100,3) for k in ("map50_95","common9","gt_weighted","360p","1080p","light_ap","small_ap75","360p_small_ap75")},flush=True)
    assert abs(report["A0_base"]["map50_95"]-.49846785)<.00002
    atomic_json(REG/"cp16a-replay.json",report)
    for tag,pred in boxes.items():
        report[tag]["scene_ci95"]=bootstrap(pred,gt,{n:v["scene_group"] for n,v in scene.items()})
        atomic_json(REG/"cp16a-replay.json",report)

if __name__ == "__main__":
    main()
