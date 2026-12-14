"""Run CP21b three-view inference against a local vLLM server. No training."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from compare_vlm import get_prediction, write_json
from cp21b import PROMPT, REVERSE
from data import _index_files
from ensemble_wevis import fuse

CFG = json.loads((HERE / "inference.json").read_bytes())


def predict(name, paths, view, alias, port):
    prompt = REVERSE if view == "reverse" else PROMPT
    for tokens, penalty in CFG["attempts"]:
        record = get_prediction(alias, name, paths, port, tokens, penalty, CFG["stop"],
                                CFG["edge"], True, view == "mirror", False, CFG["top_logprobs"],
                                text=prompt, sensor_edge=CFG["sensor_edge"], trace_retries=True)
        if (record["finish_reason"] == "stop" and not record["parse_error"]
                and not record["rejected_rows"]):
            return record
    raise ValueError(f"Invalid model output: {name} / {view}")


def scores(record):
    return [[*r[:5], s * p] for r, s, p in zip(
        record["predictions"], record["ranking_scores"], record["posterior"]["box_presence"], strict=True)]


def combine(views):
    return fuse(views, [[1.] * 12 for _ in views], CFG["view_iou"])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--stage", required=True, choices=("fold0", "full"))
    cli.add_argument("--data", type=Path, required=True, help="Directory containing Train2000 and Test1000")
    cli.add_argument("--output", type=Path, required=True, help="New directory, prevents mixing checkpoints")
    cli.add_argument("--port", type=int, default=18571)
    cli.add_argument("--workers", type=int, default=8)
    cli.add_argument("--limit", type=int, help="Run a small smoke test")
    args = cli.parse_args()
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        cli.error("workers and limit must be positive")
    val = args.stage == "fold0"
    folder = args.data / ("Train2000" if val else "Test1000")
    tables = [_index_files(folder / channel, {".jpg", ".jpeg", ".png"}) for channel in CFG["channels"]]
    names = (HERE.parent / "fold0" / "val400.txt").read_text().splitlines() if val else sorted(p.name for p in tables[0].values())
    if len(names) != (400 if val else 1000):
        raise ValueError("Unexpected number of images")
    items = {Path(n).stem: tuple(t[Path(n).stem.casefold()] for t in tables) for n in names[:args.limit]}
    args.output.mkdir(parents=True, exist_ok=False)
    alias = "cp21b-" + ("val400" if val else "test1000")

    def run(stem):
        paths = items[stem]
        rows = {}
        for view in CFG["views"]:
            record = predict(paths[0].name, paths, view, alias, args.port)
            rows[view] = scores(record)
        rows["merged"] = combine(list(rows.values()))
        return stem, rows

    with ThreadPoolExecutor(args.workers) as executor:
        outputs = dict(executor.map(run, items))
    for key in (*CFG["views"], "merged"):
        write_json(args.output / (key + ".json"), {n: rows[key] for n, rows in outputs.items()})
    print(f"{alias}: {len(outputs)} images, saved 3 views and merged predictions")


if __name__ == "__main__":
    main()
