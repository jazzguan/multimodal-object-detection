"""Serialize CP12/13 GPU work and wait for other users of the GB10."""
import fcntl
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def idle_gpu():
    with (Path.home()/".wevis-phase3-gpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        while True:
            pids = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid",
                                            "--format=csv,noheader,nounits"], text=True)
            if not pids.strip():
                break
            time.sleep(30)
        yield
