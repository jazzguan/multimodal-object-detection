"""Continue the CP4 model on Train2000 and package single-view Test1000 predictions."""
import json
import zipfile
from pathlib import Path
from types import SimpleNamespace

from run_cp2 import evaluate, run


def read(path):
    return json.loads(path.read_text())


def main():
    root = Path("runs/cp6-full")
    data = root / "data"
    data.mkdir(parents=True, exist_ok=True)
    split = Path("runs/sft-data")
    rows = read(split / "train.json") + read(split / "val.json")
    for row in rows:
        expected = [Path("data/Train2000") / view / row["name"] for view in ("visible", "infrared", "depth")]
        if list(map(Path, row["images"])) != expected or not all(p.is_file() for p in expected):
            raise ValueError(f"Invalid official triplet: {row['name']}")
    (data / "train.json").write_text(json.dumps(sorted(rows, key=lambda r: r["name"])))
    (data / "val.json").write_text("[]")
    cp4 = read(Path("runs/cp4/best.json"))
    training = root / "training"
    merged = training / "merged"
    if not all((merged / name).is_file() for name in ("model.safetensors","processor_config.json","tokenizer.json")):
        run([Path.home() / "models/deployment/venv/bin/python", "train_wevis.py",
             "--base", cp4["weights"], "--data", data, "--output", training,
             "--all-train", "--epochs", "1", "--rank", "16", "--edge", "1280"])
    if not (root / "results.zip").is_file():
        env = SimpleNamespace(eval_python=str(Path.home() / "kaggle/.venv/bin/python"))
        evaluate(env, merged, "cp6-full", cp4["config"], root, "test")
    names = {p.name for p in Path("data/Test1000/visible").iterdir() if p.suffix.lower() in (".jpg",".jpeg",".png")}
    samples = [read(p) for p in (root / "test/samples").glob("*.json")]
    if len(samples) != 1000 or {r["name"] for r in samples} != names or any(r["parse_error"] for r in samples):
        raise ValueError("Incomplete Test1000 predictions")
    final_step = read(training / "training.json")[-1]
    if final_step["images"] != len(rows) or len(rows) != 2000:
        raise ValueError("Incomplete full-data training")
    with zipfile.ZipFile(root / "results.zip") as archive:
        expected = {Path(n).stem + ".txt" for n in names}
        if len(archive.namelist()) != 1000 or set(archive.namelist()) != expected or archive.testzip():
            raise ValueError("Unexpected Test1000 archive contents")
        counts = [len(archive.read(n).splitlines()) for n in archive.namelist()]
    summary = dict(model="cp6-full", parent=cp4["weights"], training_images=len(rows),
                   validation_images=0, test_images=len(names), boxes=sum(counts),
                   empty_images=counts.count(0), max_boxes=max(counts), parse_errors=0,
                   truncated=sum(r["finish_reason"] == "length" for r in samples),
                   final_step=final_step, training_config=read(training / "config.json"))
    (root / "results-summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
