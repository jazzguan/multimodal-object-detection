"""Fold-first 4B SFT trials and class-query ablations."""
import os
from contextlib import ExitStack
from pathlib import Path

from compare_vlm import heldout, write_json
from data import _read_labels
from main import open_dataset
from phase3_fusion import baseline, evaluate, package_selected
from run_cp7a import Inference, combine, load
from run_cp8a import ALL, BASE, FOLD, predict, train
from run_cp9 import source


def main():
    os.environ["WEVIS_PHASE3"] = "1"
    os.environ["WEVIS_FOLD_DATA"] = str(FOLD)
    infer = load(Path("runs/cp7a/selected.json"))
    names, data = heldout()
    targets = [_read_labels(data[n][3]) for n in names]
    parents, weights = baseline("val", names)
    test_names = open_dataset(Path("data/Test1000"), 640, labeled=False).names
    test_parents = None
    tier = load(Path("runs/cp7a/val-400.json"))["metrics"]["map50_95"]
    root = Path("runs/cp13a")
    recipes = {"pseudocolor": dict(color=True), "flip": dict(flip=True),
               "multiscale": dict(flip=True, extra=["--train-edges", "1080", "1280", "1440"]),
               "epochs6": dict(flip=True, epochs=6)}
    def member(label, full):
        path = root/label/("full" if full else "fold0")
        opts = dict(epochs=4, cosine=True)
        opts.update(recipes[label])
        model = train(path, ALL if full else FOLD, BASE.parent/"wevis4", **opts)
        split = "test" if full else "val"
        predict(path, model, split, infer, color=opts.get("color", False))
        return source(path, split, test_names if full else names, infer)

    if (root/"results-summary.json").exists():
        winner = load(root/"selected.json")["name"]
        decision = load(root/"ablation.json")[winner]
        parents.append(source(root/winner/"fold0", "val", names, infer))
        weights.append(decision["weight"])
        test_parents, _ = baseline("test", test_names)
        test_parents.append(source(root/winner/"full", "test", test_names, infer))
    else:
        results = {}
        for label in recipes:
            results[label] = evaluate(root/label, parents, weights, member(label, False),
                                      names, targets, tier, 0.)
            write_json(root/"ablation.json", results)
        winner = max(results, key=lambda k: (results[k]["passed"], results[k]["gain"]))
        write_json(root/"selected.json", dict(name=winner, passed=results[winner]["passed"]))
        write_json(root/"val-400.json", load(root/winner/"val-400.json"))
        if results[winner]["passed"]:
            test_parents, _ = baseline("test", test_names)
            parents.append(member(winner, False))
            weights.append(results[winner]["weight"])
            test_parents.append(member(winner, True))
            package_selected(root, test_parents, weights, test_names)

    root = Path("runs/cp13b")
    def query_views(full, modes):
        path = root/("full" if full else "fold0")
        model = train(path, ALL if full else FOLD, BASE.parent/"wevis4", epochs=4,
                      cosine=True, extra=["--dynamic-query"])
        split, images = ("test", test_names) if full else ("val", names)
        with ExitStack() as stack:
            runner = Inference(model, "cp13b", split, images, stack)
            def query(label, order):
                return runner.view(path/label, infer["penalty"], classes=order, posterior=True)
            normal = query("normal", list(range(12)))
            outputs = {"normal": combine([normal], presence=True)}
            if "bidirectional" in modes:
                rev = query("reverse", list(reversed(range(12))))
                outputs["bidirectional"] = combine([normal, rev], presence=True)
            if "grouped" in modes:
                groups = [query(f"group{i}", list(range(i, 12, 3))) for i in range(3)]
                # Disjoint prompts jointly form one full-class view.
                merged = []
                for records in zip(*groups, strict=True):
                    row = dict(records[0], predictions=[], ranking_scores=[], posterior={"presence":[]},
                               rejected_rows=sum(r["rejected_rows"] for r in records),
                               seconds=sum(r["seconds"] for r in records),
                               finish_reason="length" if any(r["finish_reason"]=="length" for r in records) else "stop")
                    for i, record in enumerate(records):
                        for box, rank, prob in zip(record["predictions"], record["ranking_scores"],
                                                   record["posterior"]["presence"], strict=True):
                            if int(box[0]) % 3 == i:
                                row["predictions"].append(box)
                                row["ranking_scores"].append(rank)
                                row["posterior"]["presence"].append(prob)
                    merged.append(row)
                outputs["grouped"] = combine([normal, merged], presence=True)
        return outputs
    modes = {}
    for mode, candidate in query_views(False, ["bidirectional", "grouped"]).items():
        modes[mode] = evaluate(root/mode, parents, weights, candidate, names, targets, tier, 0.)
    from data import CLASS_NAMES
    for result in modes.values():
        chosen = next(x for x in result["comparisons"] if x["weight"] == result["weight"])
        deltas = {}
        for key, row in chosen["metrics"]["per_class"].items():
            before = result["anchor"]["per_class"][key]
            deltas[CLASS_NAMES[int(key)]] = {metric: row[metric]-before[metric]
                                             for metric in ("ap50", "ap75", "ap")}
        result["per_class_gain"] = deltas
    write_json(root/"ablation.json", modes)
    winner = max(modes, key=lambda k: (modes[k]["passed"], modes[k]["gain"]))
    write_json(root/"selected.json", dict(name=winner, passed=modes[winner]["passed"]))
    write_json(root/"val-400.json", load(root/winner/"val-400.json"))
    if modes[winner]["passed"]:
        if test_parents is None:
            test_parents, _ = baseline("test", test_names)
        candidate = query_views(True, [winner])[winner]
        package_selected(root, [*test_parents, candidate], [*weights, modes[winner]["weight"]], test_names)


if __name__ == "__main__":
    main()
