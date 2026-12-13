"""Stream one JSON object per view from the read-only DGX samples to stdout."""
import json
import math
import subprocess
import sys
from pathlib import Path


def relative_std(box, std):
    x1, y1, x2, y2 = std
    if not all(math.isfinite(v) and v >= 0 for v in std):
        raise ValueError("Invalid coordinate standard deviation")
    return (x1 + x2) / (2000 * max(box[3], 1e-4)) + (y1 + y2) / (2000 * max(box[4], 1e-4))


def summarize_record(record):
    """CP21a can use the same predictions, posterior and ranking_scores schema."""
    post = record["posterior"]
    rows = zip(record["predictions"], record["ranking_scores"], post["box_presence"],
               post["coordinate_std"], strict=True)
    summary = [[*b[:5], s*p, relative_std(b, std)] for b,s,p,std in rows]
    if any(not all(map(math.isfinite, row)) for row in summary):
        raise ValueError(record["name"])
    return summary


def fetch():
    directory = Path("runs/cp20-relstd/raw_atoms")
    directory.mkdir(parents=True, exist_ok=True)
    command = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
               "dgx", "~/wevis-cp17/.venv/bin/python", "-B", "-"]
    with Path(__file__).open("rb") as script, subprocess.Popen(command, stdin=script, stdout=subprocess.PIPE) as process:
        seen = set()
        for line in process.stdout:
            key, split, data = json.loads(line)
            keys = {"cp16a_highres", "cp16a_mirror"} | {
                f"sft_{model}_{v}" for model in ("gray", "pseudocolor", "wevis4") for v in ("normal", "mirror", "scale")}
            if key not in keys or split not in ("val","test") or (key,split) in seen:
                raise ValueError((key,split))
            seen.add((key,split))
            path = directory / f"{key}-{split}.json"
            path.with_suffix(".tmp").write_text(json.dumps(data, allow_nan=False, separators=(",",":")), encoding="utf8")
            path.with_suffix(".tmp").replace(path)
        if process.wait() or len(seen)!=22:
            raise RuntimeError("Incomplete DGX extraction")


def main():
    home = Path.home()
    for split, count in (("val", 400), ("test", 1000)):
        paths = {f"cp16a_{v}": home / "wevis-cp15/runs/cp16a/wevis4" / split / v
                 for v in ("highres", "mirror")}
        for model in ("gray", "pseudocolor", "wevis4"):
            for view in ("normal", "mirror", "scale"):
                paths[f"sft_{model}_{view}"] = home / "wevis-cp11/runs/cp11a/sft" / model / split / view / split
        for key, folder in paths.items():
            result = {}
            for file in sorted((folder / "samples").glob("*.json")):
                record = json.loads(file.read_bytes())
                stem = Path(record["name"]).stem
                if stem in result or record.get("parse_error") or record.get("finish_reason") == "length":
                    raise ValueError(str(file))
                result[stem] = summarize_record(record)
            if len(result) != count:
                raise ValueError((folder, len(result), count))
            print(json.dumps([key, split, result], allow_nan=False, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--fetch"]:
        fetch()
    else:
        main()
