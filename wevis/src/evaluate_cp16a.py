"""Evaluate CP16a using complete per-box posteriors, and run the Train2000 gate."""
import math
import os
import subprocess
import sys
from pathlib import Path
from statistics import mean

from PIL import Image
from run_cp16a import ROOT, fit, infer, read, validate
from compare_vlm import heldout, write_json
from data import CLASS_NAMES, _read_labels
from ensemble_wevis import fuse
from main import open_dataset
from metrics import evaluate_map
from run_cp11b import small_metrics

VIEWS = ("highres", "mirror", "scale1280")


def scores(rec, legacy=False):
    post = rec["posterior"]
    p = post["presence"] if legacy and "box_presence" not in post else post["box_presence"]
    return [[*b[:5], s*q] for b,s,q in zip(rec["predictions"],rec["ranking_scores"],p,strict=True)]


def atoms(split, names):
    result = []
    for n in names:
        views = []
        for v in VIEWS:
            r = read(ROOT/"wevis4"/split/v/"samples"/(n+".json"))
            assert r["name"] == n
            validate(r)
            views.append(scores(r))
        result.append(views)
    return result


def combine(views, weights, threshold):
    return fuse(views,[[w]*12 for w in weights],threshold)


def summary(boxes, targets):
    m = evaluate_map(boxes,targets)
    rows = m["per_class"]
    common = [v["ap"] for c,v in rows.items() if CLASS_NAMES[c] not in ("boat","tricycle","ball")]
    return dict(**m, common9=mean(common),gt_weighted=sum(v["ap"]*v["gt"] for v in rows.values())/sum(v["gt"] for v in rows.values()),
                sign75=rows[CLASS_NAMES.index("sign")]["ap75"],person75=rows[CLASS_NAMES.index("person")]["ap75"],
                light=rows[CLASS_NAMES.index("light")]["ap"])


def cp11_pool(names, candidates):
    root = Path("runs")
    base = read(root/"cp11a/selected.json")
    assert base == dict(families=["sft","legacy"],score="continue",iou=.65)
    extra = read(root/"cp11b/selected.json")
    folders, weights = [], []
    for family in base["families"]:
        for model in ("gray","pseudocolor","wevis4"):
            if family=="sft":
                folder = root/"cp11a/sft"/model/"val"
            elif model=="gray":
                folder = root/"cp8b/recall"
            else:
                folder = root/"cp9"/model/"fold0"
            for view in ("normal","mirror","scale"):
                folders.append(folder/view/"val/samples")
                weights.append(.5 if model=="pseudocolor" else 1.)
    count = len(folders)
    tile_weight = sum(weights)/3
    for model in extra["models"]:
        folders.append(root/"cp11b/legacy"/model/"val"/extra["view"]/"samples")
        weights.append(tile_weight)
    anchor, added = [], []
    for n,candidate in zip(names,candidates,strict=True):
        rows = []
        for i,folder in enumerate(folders):
            r = read(folder/(n+".json"))
            assert r["name"]==n
            rows.append(scores(r,True) if i<count else r["predictions"])
        anchor.append(combine(rows,weights,.65))
        added.append(combine(rows+candidate,weights+[1.]*3,.65))
    return anchor,added


def export(split,names,boxes):
    expected = 400 if split=="val" else 1000
    assert len(set(names))==len(names)==len(boxes)==expected
    for detections in boxes:
        for cls,x,y,w,h,s in detections:
            assert int(cls)==cls and 0<=cls<12 and 0<w<=1 and 0<h<=1
            assert all(math.isfinite(v) and 0<=v<=1 for v in (x,y,w,h,s))
    write_json(ROOT/"export-input"/("fold0_val.json" if split=="val" else "test1000.json"),
               {Path(n).stem:b for n,b in zip(names,boxes,strict=True)})


def main():
    names,data = heldout()
    targets = [_read_labels(data[n][3]) for n in names]
    sizes = []
    for n in names:
        with Image.open(data[n][0]) as im:
            sizes.append(im.size)
    views = atoms("val",names)
    boxes = [combine(v,[1.,1.,1.],.55) for v in views]
    single = summary(boxes,targets)
    small = small_metrics(boxes,targets,[w*h for w,h in sizes])
    slices = {}
    for size in sorted(set(sizes)):
        idx = [i for i,s in enumerate(sizes) if s==size]
        slices[str(size)] = dict(n=len(idx),**evaluate_map([boxes[i] for i in idx],[targets[i] for i in idx]))
    cp13 = read(Path("runs/cp13a/epochs6/fold0/val-400.json"))["metrics"]
    checks = {key:0 for key in ("final_parse_errors","final_truncations","rejected_rows","retries","retry_truncations","retry_parse_errors")}
    for retry in (ROOT/"wevis4/val/retries").glob("*/*.json"):
        r = read(retry)
        checks["retries"] += 1
        checks["retry_parse_errors"] += bool(r["parse_error"])
        checks["retry_truncations"] += r["finish_reason"] == "length"
    for v in VIEWS:
        files = list((ROOT/"wevis4/val"/v/"samples").glob("*.json"))
        assert {f.name for f in files}=={n+".json" for n in names}
        checks["rejected_rows"] += sum(read(f)["rejected_rows"] for f in files)
    report = dict(validation=checks,single=single,small=small,slices=slices,baseline=cp13,delta=single["map50_95"]-cp13["map50_95"],
                  views={k:evaluate_map([v[i] for v in views],targets) for i,k in enumerate(VIEWS)},
                  count=len(names),parse_errors=0,truncations=0)
    write_json(ROOT/"val-400.json",report)
    cp14 = Path("runs/cp14a")
    if (cp14/"selected.json").is_file():
        from cp16a_anchor import pool
        anchor,added = pool(names,sizes,views)
        parent = "cp14a"
    else:
        anchor,added = cp11_pool(names,views)
        parent = "cp11b"
    before,after = (summary(b,targets) for b in (anchor,added))
    gain = {k:after[k]-before[k] for k in ("map50","map75","map50_95","common9","gt_weighted","sign75","person75","light")}
    class_gain = {k:single[k+"75"]-cp13["per_class"][str(CLASS_NAMES.index(k))]["ap75"] for k in ("sign","person")}
    gate = single["map50_95"]>=.442 or (single["map50_95"]>=.438 and min(class_gain.values())>=.003 and gain["common9"]>=.003)
    report.update(anchor=parent,anchor_flat=before,with_candidate_flat=after,pool_gain=gain,
                  class_gain_vs_cp13=class_gain,secondary_min_each_ap75_gain=.003,promoted=gate)
    write_json(ROOT/"val-400.json",report)
    if gate:
        cfg = read(ROOT/"smoke.json")["chosen"]
        export("val",names,boxes)
        model = fit("test",cfg)
        test = open_dataset(Path("data/Test1000"),640,labeled=False)
        assert len(set(test.names))==1000
        recipe = [(v,1280 if v=="scale1280" else cfg["rgb"],960 if v=="scale1280" else cfg["sensor"]) for v in VIEWS]
        infer(model,"cp16a-full",ROOT/"wevis4/test",test.names,dict(zip(test.names,test.samples,strict=True)),recipe,8)
        export("test",test.names,[combine(v,[1.,1.,1.],.55) for v in atoms("test",test.names)])
        write_json(ROOT/"export-input/meta.json",dict(module_id="cp16a",paradigm="vlm_whole",backbone_family="wevis4",
                   split_alignment="cp6_fold0",score_type="box_presence",area_gate_norm=None,skip_lowres=False,model="cp16a/wevis4",format="[class,cx,cy,w,h,score] normalized",
                   score="box_presence * ranking_scores",fusion_iou=.55,views=recipe,fold0_val=400,test1000=1000))
        importer = Path(os.environ.get("CP20_IMPORTER",Path(__file__).with_name("import_module.py")))
        if not importer.is_file():
            importer = ROOT/"code/import_module.py"
        stage = ROOT/"export-input"
        if not (ROOT/"module_export").exists():
            subprocess.run([sys.executable,importer,"--meta",stage/"meta.json","--fold0",stage/"fold0_val.json",
                            "--test",stage/"test1000.json","--registry",stage/"registry",
                            "--split",Path("split-groups.json")],check=True)
            (stage/"registry/cp16a").rename(ROOT/"module_export")
    write_json(ROOT/"completed.json",dict(promoted=gate,validated_views=1200,test_views=3000 if gate else 0))


if __name__=="__main__":
    main()
