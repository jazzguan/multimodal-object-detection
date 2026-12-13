"""Serialize parallel Phase 3/4 GPU work on the single DGX GB10."""
import fcntl
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def idle_gpu(poll_seconds: int = 30, grace_seconds: int = 3):
    lock_path = Path.home() / ".wevis-phase3-gpu.lock"
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        while True:
            pids = subprocess.check_output(
                ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
                text=True,
            )
            if not pids.strip():
                if grace_seconds > 0:
                    time.sleep(grace_seconds)
                    recheck = subprocess.check_output(
                        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
                        text=True,
                    )
                    if not recheck.strip():
                        break
                else:
                    break
            time.sleep(poll_seconds)
        yield
