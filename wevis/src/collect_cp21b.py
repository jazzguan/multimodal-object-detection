"""Fetch only CP21b reports and posterior JSONs and verify each against DGX."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parent / "runs/cp21b"
SSH = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
       "-o", "ForwardAgent=no", "-o", "StrictHostKeyChecking=yes",
       "dgx", "cd ~/wevis-cp15/runs/cp21b && "]
FILES = {
    "smoke": "depth.json smoke.json smoke/*/samples/*.json smoke/training/*.json",
    "val400": "val-400.json fold0/training/*.json val400/*.json val400/*/samples/*.json",
    "test1000": "completed.json sha256.txt full/training/*.json test1000/*.json test1000/*/samples/*.json",
}


def fetch(stage):
    paths = FILES[stage]
    if stage != "smoke":
        paths += f" $(find {stage} -path '*/retries/*/*.json' -type f)"
    manifest = subprocess.check_output([*SSH[:-1], SSH[-1]+"sha256sum "+paths]).decode()
    expected = {name: digest for digest, name in (line.split("  ", 1) for line in manifest.splitlines())}
    archive = subprocess.check_output([*SSH[:-1], SSH[-1]+"tar czf - "+paths])
    data = {}
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        for member in tar:
            name = member.name
            if not member.isfile() or not (ROOT/name).resolve().is_relative_to(ROOT.resolve()):
                raise ValueError(name)
            content = tar.extractfile(member).read()
            if hashlib.sha256(content).hexdigest() != expected[name]:
                raise ValueError(name)
            if name.endswith(".json"):
                json.loads(content)
            data[name] = content
    if data.keys() != expected.keys():
        raise ValueError("Incomplete transfer")
    names = set()
    for view in ("highres", "mirror", "reverse"):
        records = {k.split("/")[-1]:json.loads(v) for k,v in data.items()
                   if k.startswith(f"{stage}/{view}/samples/")}
        if len(records) != {"smoke":10, "val400":400, "test1000":1000}[stage] or (names and names != records.keys()):
            raise ValueError(view)
        names = set(records)
        for key, rec in records.items():
            if key != rec["name"]+".json" or rec["finish_reason"] != "stop" or rec["parse_error"]:
                raise ValueError(key)
            for field in ("coordinate_std", "coordinate_entropy", "presence", "box_presence", "expected_boxes"):
                if len(rec["posterior"][field]) != len(rec["predictions"]):
                    raise ValueError((key, field))
    for name, content in data.items():
        path = ROOT/name
        if path.exists() and path.read_bytes() != content:
            raise ValueError(f"Local file differs: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected[name]:
            raise ValueError(name)
    (ROOT/f"{stage}-sha256.txt").write_bytes(manifest.encode())
    print(stage, len(data), "files verified,", len(names)*3, "posterior records")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=FILES)
    fetch(parser.parse_args().stage)
