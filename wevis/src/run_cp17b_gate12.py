"""Linux training driver. Run from wevis/src with the CP17 training environment."""
import contextlib
import fcntl
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
BASE = Path("runs/cp17b-gate12")
LOCK = Path.home() / ".wevis-phase3-gpu.lock"
os.environ.update(YOLO_OFFLINE="true", HF_HUB_OFFLINE="1", WANDB_MODE="disabled",
                  OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1")


def log(*items):
    print(time.strftime("%F %T"), *items, flush=True)


def worker():
    mode, fd = sys.argv[1:3]
    assert os.path.samestat(os.fstat(int(fd)), LOCK.stat())
    fcntl.flock(int(fd), fcntl.LOCK_EX | fcntl.LOCK_NB)
    del sys.argv[1:3]
    import phase4_gpu
    phase4_gpu.idle_gpu = contextlib.nullcontext  # inherited exclusive lock
    if mode == "infer":
        import infer_cp17a
        infer_cp17a.main("b")
        return
    import train_cp17a as t
    import torch
    update, save = t.update, t.save
    losses = []
    start = None

    def observed(model, criterion, opt, ema, x, gt, args, epoch, factor, device, stats):
        nonlocal start
        if start is None:
            start = time.monotonic()
        result = update(model, criterion, opt, ema, x, gt, args, epoch, factor, device, stats)
        if not math.isfinite(result[0]):
            raise RuntimeError("nonfinite loss")
        if not args.probe_steps and args.micro != args.batch:
            raise RuntimeError("training OOM fallback")
        if epoch == 0 and len(losses) < 25:
            losses.append(result[0])
            if len(losses) == 25:
                torch.cuda.synchronize()
                elapsed = time.monotonic() - start
                report = dict(losses=losses, seconds=elapsed, images_s=200/elapsed,
                              allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
                              reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
                              **t.epoch_stats(stats, 10.))
                save(args.output / "first25.json", report)
                log("first25", report)
        return result

    def on_save(path, data):
        save(path, data)
        if path.name == "history.json":
            log(path, data[-1]["epoch"], data[-1]["map50_95"])
            if path.parent.name.endswith("1536x864") and len(data) == 6 and data[-1]["map50_95"] < .25:
                log("STOP 1536x864 epoch 6 mAP < 25%, skip remaining training and 1280")
                raise SystemExit(26)

    t.update, t.save = observed, on_save
    t.main("b")


def run(lock):
    def child(mode, args):
        log(mode, *args)
        fd = lock.fileno()
        return subprocess.run([sys.executable, "-u", __file__, mode, str(fd), *args],
                              pass_fds=(fd,)).returncode

    def train(size, batch, out, probe=False):
        args = f"--fold 0 --epochs 12 --batch {batch} --grad-accum {8//batch} --amp bf16 --size {size} --fixed-size --clip-grad-norm 10 --backbone-lr 1.25e-5 --neck-lr 1.5e-4 --head-lr 1.5e-4 --sensor-lr 5e-4 --output {out}".split()
        return child("train", args + (["--probe-steps", "5"] if probe else []))

    from cp17_detector import Samples
    assert [len(Samples(s, 0)) for s in ("train", "val")] == [1600, 400]
    speeds = {}
    for b in (4, 2):
        out = BASE / f"probe{b}"
        if train("1536x864", b, out, True):
            log("probe failed", b)
            continue
        p = json.loads((out / "probe.json").read_text())
        log("probe", p)
        if p["micro"] == b and p["peak_reserved"] < 40*2**30:
            speeds[b] = statistics.median(p["seconds"][1:])
    if not speeds:
        raise RuntimeError("No eligible batch")
    b = 4 if speeds.get(4, math.inf) < .95 * speeds.get(2, math.inf) else 2
    log("median seconds", speeds, "selected", b)
    for size in ("1536x864", "1280"):
        out = Path(f"runs/cp17b-gate12-f0-{size}")
        out.mkdir()
        rc = train(size, b, out)
        if rc == 26:
            return
        if rc:
            raise RuntimeError(f"train failed {rc}")
        for name in ("tri", "zero"):
            args = f"--checkpoint {out}/best.pt --split val --sizes {size} --no-flip --output {out}/{name}.json".split()
            if child("infer", args + (["--zero-sensor"] if name == "zero" else [])):
                raise RuntimeError(f"{name} inference failed")
    log("DONE")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        worker()
    else:
        with LOCK.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for delay in (0, 3):
                time.sleep(delay)
                if subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid",
                                            "--format=csv,noheader,nounits"]).strip():
                    raise RuntimeError("GPU busy")
            log("exclusive lock, idle GPU, PID", os.getpid())
            run(lock)
        log("lock released")
