"""Fuse completed folds flat and select the export policy on complete OOF predictions."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED
import shutil
import subprocess
import sys

import numpy as np

from archive_checkpoint import verify_test_zip
from cp17_detector import ROOT, Samples, _clusters, module_meta, read, save, write_cache
from eval_cp18a import OUT, POLICIES, xclass


def flat_vote(folds):
    views = []
    for rows in folds:
        arr = np.asarray(rows, dtype=float).reshape(-1, 6)
        half = arr[:, 3:5] / 2
        corners = np.column_stack((arr[:, 1:3] - half, arr[:, 1:3] + half))
        views.append((corners, arr[:, 5], arr[:, 0].astype(int)))
    merged = []
    for box, score, label, _ in _clusters(views, [1.] * len(views), .65):
        center = (box[:2] + box[2:]) / 2
        merged.append([int(label), *center, *(box[2:] - box[:2]), score / len(views)])
    return xclass(merged, 100)


def pack(path, predictions, samples):
    tmp = path.with_suffix(".tmp")
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as archive:
        for name, rows in predictions.items():
            archive.writestr(name + ".txt", "".join(" ".join(map(str, row)) + "\n" for row in rows))
    verify_test_zip(tmp, Path(samples[0][1]["visible"]).parent)
    tmp.replace(path)


def merge(k):
    from finish_cp17a import rank, summarize
    test = Samples("test", 0)
    trials = {}
    for policy in POLICIES:
        dest = OUT / policy
        folds = [read(dest / f"fold{i}_test1000_top150.json") for i in range(k)]
        names = {Path(n).stem for n, _, _ in test}
        if any(set(cache) != names for cache in folds):
            raise ValueError("Incomplete Test1000 cache")
        fused = {n: flat_vote([cache[n] for cache in folds]) for n in sorted(names)}
        write_cache(dest / f"test1000_{k}fold.json", fused, test)
        pack(dest / f"results_{k}fold.zip", fused, test)
        if k == 5:
            oof, val = {}, []
            for i in range(k):
                samples = Samples("val", i)
                part = read(dest / f"fold{i}_val400_top150.json")
                if set(part) != {Path(n).stem for n, _, _ in samples} or part.keys() & oof.keys():
                    raise ValueError(f"OOF fold {i} misaligned")
                oof.update({n: rows[:100] for n, rows in part.items()})
                val.extend(samples)
            if len(oof) != 2000:
                raise ValueError("Incomplete OOF")
            write_cache(OUT / f"oof_2000_{policy}.json", oof, val)
            score = summarize(oof, val)
            classes = score["per_class"].values()
            score["gt_weighted"] = sum(r["gt"]*r["ap"] for r in classes) / sum(r["gt"] for r in classes)
            trials[policy] = score
    if k < 5:
        return
    winner = max(POLICIES, key=lambda p: rank(trials[p]))
    module = OUT / "module_export"
    module.mkdir(exist_ok=True)
    oof_file = OUT / f"oof_2000_{winner}.json"
    shutil.copyfile(oof_file, module / "oof_2000.json")
    oof = read(oof_file)
    fold0 = Samples("val", 0)
    write_cache(module / "fold0_val.json", {Path(n).stem: oof[Path(n).stem] for n, _, _ in fold0}, fold0)
    shutil.copyfile(OUT / winner / "test1000_5fold.json", module / "test1000.json")
    meta = module_meta("a", False, winner == "sahi_fixed")
    meta.update(module_id="cp18a", split_alignment="cp6_5fold_oof", policy=winner)
    save(module / "meta.json", meta)
    with TemporaryDirectory(dir=OUT) as registry:
        subprocess.run([sys.executable, str(ROOT / "cp20_import_check.py"), "--registry", registry,
                        "--data", str(Path(test[0][1]["visible"]).parents[2]), "--groups", str(OUT / "groups.json"),
                        "--meta", str(module / "meta.json"), "--fold0", str(module / "fold0_val.json"),
                        "--oof", str(module / "oof_2000.json"), "--test", str(module / "test1000.json")], check=True)
    shutil.copyfile(OUT / winner / "results_5fold.zip", OUT / "results.zip")
    verify_test_zip(OUT / "results.zip", Path(test[0][1]["visible"]).parent)
    save(OUT / "oof-2000.json", dict(count=2000, selected=winner, metrics=trials[winner], trials=trials))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folds", type=int, choices=[2, 3, 5])
    merge(cli.parse_args().folds)
