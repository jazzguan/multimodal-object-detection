"""Hold the Phase 4 lock around the complete CP18a GPU job."""
from pathlib import Path
from contextlib import nullcontext
from datetime import datetime
import os
import subprocess
import sys

from audit_cp18a import audit
from eval_cp18a import OUT, export
from merge_cp18a_folds import merge


def run_stage(action, fold, args, log):
    with log.open("a", buffering=1) as output:
        proc = subprocess.Popen([sys.executable, "-u", __file__, action, str(fold), *args],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:
            output.write(f"{datetime.now().isoformat(timespec='seconds')} {line}")
        if proc.wait():
            raise RuntimeError(f"{action} fold {fold} failed, see {log}")


def run():
    from phase4_gpu import idle_gpu
    OUT.mkdir(parents=True, exist_ok=True)
    audit()
    with idle_gpu():
        print("lock acquired, GPU utilization", subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader"], text=True).strip(), flush=True)
        for fold in range(5):
            dest = OUT / f"fold{fold}-tri"
            dest.mkdir(exist_ok=True)
            if fold:
                args = ["--fold", str(fold), "--size", "1280", "--batch", "4", "--grad-accum", "2",
                        "--epochs", "20", "--amp", "bf16", "--output", str(dest)]
                if (dest / "last.pt").exists():
                    args += ["--resume", str(dest / "last.pt")]
                run_stage("train", fold, args, dest / "train.log")
            if not (dest / "export.done").exists():
                run_stage("export", fold, [], dest / "export.log")
                (dest / "export.done").touch()
            if fold + 1 in (2, 3, 5):
                merge(fold + 1)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        run()
    elif sys.argv[1] == "train":
        from train_cp17a import main
        del sys.argv[1:3]
        main(gpu_context=nullcontext)
    elif sys.argv[1] == "export":
        export(int(sys.argv[2]))
