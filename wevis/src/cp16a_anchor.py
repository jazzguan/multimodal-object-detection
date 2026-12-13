"""Reproduce the CP14a outer-fold anchor and add the CP16a views before clustering."""
from types import ModuleType
from pathlib import Path
from run_cp16a import read


def pool(names,sizes,candidates):
    workspace = Path(__file__).resolve().parent
    root = workspace/"runs/cp14a"
    file = workspace/"cp14_cache.py"
    fusion = ModuleType("cp14_readonly")
    exec(compile(file.read_bytes(),str(file),"exec"), fusion.__dict__)
    report = read(root/"val-400.json")
    manifest = read(root/"atoms/val/manifest.json")["names"]
    index = {n:i for i,n in enumerate(manifest)}
    assert len(index)==len(names)==400 and set(index)==set(names)
    base,added = [None]*len(names),[None]*len(names)
    for fold,outer in enumerate(report["outer"]):
        ids = [i for i,n in enumerate(names) if report["fold_by_name"][n]==fold]
        weights,area,eps,protect = outer["config"]
        weights = dict(zip(report["keys"],weights,strict=True))
        batches = {}
        for k,w in weights.items():
            if not w:
                continue
            file = root/"atoms/val"/(k+(str(eps) if k in fusion.TILES else "")+".json")
            cached = read(file)
            batches[k] = [cached[index[names[i]]] for i in ids]
        dimensions = [sizes[i] for i in ids]
        def merge():
            return fusion.combine(batches,dimensions,weights,area=area,protect=protect)
        before = merge()
        for j in range(3):
            key = f"cp16a_view{j}"
            batches[key] = [candidates[i][j] for i in ids]
            weights[key] = 1/3
        for i,b,a in zip(ids,before,merge(),strict=True):
            base[i],added[i] = b,a
    assert all(x is not None for x in base)
    return base,added
