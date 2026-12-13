"""Run asymmetric full-frame CP16a smoke tests and gated training on GB10."""
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

os.environ.update(WEVIS_PHASE4="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                  OMP_NUM_THREADS="4", WEVIS_FOLD_DATA="runs/cp6-folds/fold0")
from PIL import Image
from compare_vlm import get_prediction, heldout, write_json
from run_cp2 import run, serving
from run_cp8a import FOLD, BASE, TRAIN, train
from vision_pilot import load_views

ROOT = Path("runs/cp16a")
MODEL = BASE.parent / "wevis4"
STOP = ["<|im_end|>", "<|endoftext|>"]


def read(path):
    return json.loads(path.read_text())


def validate(record):
    if record["parse_error"] or record["finish_reason"] != "stop":
        raise ValueError((record["name"], record["parse_error"], record["finish_reason"]))
    count = len(record["predictions"])
    for field in ("box_presence", "presence", "coordinate_entropy", "coordinate_std"):
        if len(record["posterior"][field]) != count:
            raise ValueError((record["name"], field))
    if len(record["ranking_scores"]) != count:
        raise ValueError(record["name"])


def infer(weights, alias, root, names, data, views, workers, *, packed=False, color=False, prompts=None):
    root.mkdir(parents=True, exist_ok=True)
    jobs = [(view, rgb, sensor, n) for view, rgb, sensor in views for n in names]
    def path(job):
        return root/job[0]/"samples"/(job[3]+".json")
    def request(job):
        view, rgb, sensor, name = job
        options = {} if prompts is None else dict(text=prompts[view], trace_retries=True)
        for i, penalty in enumerate((1.08, 1.18)):
            rec = get_prediction(alias, name, data[name], 18571, 1280 if not i else 2048,
                                 penalty, STOP, rgb, color, view=="mirror", False, 20, sensor_edge=sensor, packed=packed, **options)
            try:
                validate(rec)
                if (packed or prompts is not None) and rec["rejected_rows"]:
                    raise ValueError("Rejected grounding rows")
            except ValueError:
                write_json(root/"retries"/view/(name+f".{i}.json"), rec)
                if i:
                    raise
            else:
                write_json(path(job), rec)
                return
    todo = [j for j in jobs if not path(j).is_file()]
    if todo:
        with serving(weights, alias, root/"server.log"), ThreadPoolExecutor(workers) as pool:
            list(pool.map(request, todo))
    for j in jobs:
        validate(read(path(j)))


def smoke(names, data):
    small, large = [], []
    for name in names:
        with Image.open(data[name][0]) as im:
            (small if im.size == (640,360) else large).append(name)
    assert len(small)==32 and len(large)==368
    sample = small[:2]+large[:8]
    reports = []
    for rgb, sensor in [(1600,960),(1920,896)]:
        root = ROOT/"smoke"/str(rgb)
        root.mkdir(parents=True,exist_ok=True)
        for name in sample:
            dims = [im.size for im in load_views(data[name][:3],rgb,sensor)]
            assert dims == ([(640,360)]*3 if name in small else
                            [(rgb,round(rgb*9/16)),(sensor,round(sensor*9/16)),(sensor,round(sensor*9/16))])
        training = root/"training"
        if not (training/"training.json").is_file() or len(read(training/"training.json")) != 3 or "val_loss" not in read(training/"training.json")[-1]:
            if training.exists():
                training.rename(root/f"interrupted-{time.time_ns()}")
            run([TRAIN,"train_wevis.py","--smoke","--epochs","3","--data",FOLD,"--base",MODEL,
                 "--output",training,"--edge",str(rgb),"--sensor-edge",str(sensor),"--augment","flip","--cosine"])
        logs = read(training/"training.json")
        infer(MODEL, f"cp16a-smoke-{rgb}",root,sample,data,[("highres",rgb,sensor)],1)
        recs = [read(root/"highres"/"samples"/(n+".json")) for n in sample]
        reports.append(dict(rgb=rgb,sensor=sensor,optimizer_steps=len(logs),accumulate=4,
                            step_seconds=mean(r["step_seconds"] for r in logs),
                            peak_allocated_gib=max(r["peak_allocated_gib"] for r in logs),
                            seconds_per_image=mean(r["seconds"] for r in recs), count=len(recs),
                            retries=len(list((root/"retries").glob("*/*.json"))),oom=0,
                            truncations=sum(r["finish_reason"]=="length" for r in recs),
                            parse_errors=sum(bool(r["parse_error"]) for r in recs)))
        write_json(ROOT/"smoke.json",dict(configurations=reports))
    a,b = reports
    chosen = a if (b["step_seconds"]>2*a["step_seconds"] or b["seconds_per_image"]>2*a["seconds_per_image"]) else b
    write_json(ROOT/"smoke.json",dict(configurations=reports,chosen=chosen))
    return chosen


def fit(split, setting):
    data = FOLD
    rgb,sensor = setting["rgb"],setting["sensor"]
    extra = ["--edge",str(rgb),"--sensor-edge",str(sensor),"--tile-prob","0"]
    if split=="test":
        data = ROOT/"full-data"
        write_json(data/"train.json",read(FOLD/"train.json")+read(FOLD/"val.json"))
        write_json(data/"val.json",[])
        extra.append("--all-train")
    return train(ROOT/"wevis4"/("fold0" if split=="val" else "full"),data,MODEL,6,
                 cosine=True,flip=True,extra=extra)


def main():
    names,data = heldout()
    for part,count in (("train",1600),("val",400)):
        manifest = read(FOLD/(part+".json"))
        assert len(manifest)==count
        for row in manifest:
            for image,channel in zip(row["images"],("visible","infrared","depth"),strict=True):
                expected = Path("data/Train2000")/channel/row["name"]
                assert Path(image).resolve()==expected.resolve()
    setting = smoke(names,data)
    weights = fit("val",setting)
    views = [("highres",setting["rgb"],setting["sensor"]),("mirror",setting["rgb"],setting["sensor"]),
             ("scale1280",1280,960)]
    infer(weights,"cp16a-fold0",ROOT/"wevis4/val",names,data,views,8)
    from evaluate_cp16a import main as evaluate
    evaluate()


if __name__ == "__main__":
    main()
