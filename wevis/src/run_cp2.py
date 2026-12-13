"""Run the CP2 one-factor experiments in order, then package only the validation winner."""
import argparse
import json
import os
import subprocess
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path


def run(command):
    print("Running", [str(x) for x in command], flush=True)
    if (os.environ.get("WEVIS_PHASE4") or os.environ.get("WEVIS_PHASE3")) and "train_wevis.py" in command:
        from phase4_gpu import idle_gpu
        with idle_gpu():
            subprocess.run(command, check=True)
    else:
        subprocess.run(command, check=True)


@contextmanager
def serving(model, alias, log):
    from contextlib import nullcontext
    if os.environ.get("WEVIS_PHASE4") or os.environ.get("WEVIS_PHASE3"):
        from phase4_gpu import idle_gpu
        guard = idle_gpu()
    else:
        guard = nullcontext()
    with guard, log.open("w") as output:
        proc = subprocess.Popen(["bash","serve_wevis.sh",str(model),alias], stdout=output, stderr=subprocess.STDOUT)
        try:
            for _ in range(180):
                if proc.poll() is not None:
                    raise RuntimeError(f"Server exited, see {log}")
                try:
                    with urllib.request.urlopen("http://127.0.0.1:18571/v1/models", timeout=3) as r:
                        if any(v["id"]==alias for v in json.load(r)["data"]):
                            break
                except OSError:
                    pass
                time.sleep(2)
            else:
                raise TimeoutError(log)
            yield
        finally:
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=180)


def flags(config):
    args = ["--edge", str(config["edge"])]
    if config.get("pseudocolor"):
        args.append("--pseudocolor")
    return args


def evaluate(env, source, alias, config, out, split):
    with serving(source, alias, out/f"server-{split}.log"):
        run([env.eval_python, "compare_vlm.py", "--model",alias, "--split",split, "--output",out,*flags(config)])


def trial(env, out, config, extra=()):
    out.mkdir(parents=True, exist_ok=True)
    trained = out/"training"
    source = trained/"merged"
    if not (source/"config.json").is_file():
        command = [env.train_python,"train_wevis.py","--base",env.base,"--output",trained,*flags(config)]
        if config.get("oversample"):
            command.append("--oversample")
        if config["augment"]:
            command += ["--augment",*config["augment"]]
        run([*command,*extra])
    if not (out/"val-400.json").exists():
        evaluate(env,source,out.name,config,out,"val")
    return read_result(out,source,config)


def read_result(out, source, config):
    data = json.loads((out/"val-400.json").read_text())
    if data["count"]!=400:
        raise ValueError(out)
    return dict(output=str(out), model=data["model"], weights=str(source), config=config,
                metrics=data["metrics"], parse_errors=data["parse_errors"], truncated=data["token_limit_replies"])


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--output",type=Path,default=Path("runs/cp2"))
    cli.add_argument("--base",type=Path,required=True)
    cli.add_argument("--train-python",default=str(Path.home()/"models/deployment/venv/bin/python"))
    cli.add_argument("--eval-python",default=str(Path.home()/"kaggle/.venv/bin/python"))
    args=cli.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    cp1=Path("runs/cp1")
    best=read_result(cp1,cp1/"merged",dict(augment=[],edge=960))
    records=[best]
    gray_reference=None
    for name in ["geometry","noise","oversample","mosaic","edge1080","edge1280","pseudocolor"]:
        # Both resolution alternatives share the same pre-resolution parent.
        if name=="edge1080":
            gray_reference=best
        parent=gray_reference if name=="edge1280" else best
        config=dict(parent["config"])
        if name in ("geometry","noise","mosaic"):
            config["augment"]=[*config["augment"],name]
        elif name.startswith("edge"):
            config["edge"]=int(name[4:])
        else:
            config[name]=True
        current=trial(args,args.output/name,config)
        current["parent"]=parent["model"]
        records.append(current)
        if current["metrics"]["map50_95"]>best["metrics"]["map50_95"]:
            best=current
        temp=args.output/"ablation.tmp"
        temp.write_text(json.dumps(dict(best=best, trials=records),indent=2))
        os.replace(temp,args.output/"ablation.json")
    out=Path(best["output"])
    if not (out/"results.zip").exists():
        evaluate(args,best["weights"],best["model"],best["config"],out,"test")


if __name__=="__main__":
    main()
