import sys, json
from pathlib import Path
sys.path.insert(0, r"D:\NN"); sys.path.insert(0, r"D:\NN\work")
import ensemble
from auto_pipeline import BASE_MEMBERS, load_members, evaluate
from competition import WORK
items = [(p, sz) for p, sz in load_members("val", "0").values()]
truth = ensemble.labels()
base = evaluate(items, truth, 0.75)[0]
flip = json.loads((WORK/"ensemble_cache"/"flip_08f6c5ebacf9f16f.json").read_text())
models = [p for p,_ in items] + [flip]
print(json.dumps({"base7": round(base,5), "plus_flip26m": round(ensemble.average_precision(ensemble.fuse(models,0.75), truth)[0],5)}))
