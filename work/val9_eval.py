import sys
sys.path.insert(0, r"D:\NN")
from pathlib import Path
import ensemble
from auto_pipeline import BASE_MEMBERS, scaled, evaluate

NEW = Path(r"D:\NN\work\checkpoints\cloud-26m-1152-cont39-ep34-best.pt")
LOC = Path(r"D:\NN\work\runs\local-26m-1344-ft-v1\weights\best.pt")

items = []
for tag, path, imgsz, w, fr in BASE_MEMBERS:
    items.append((scaled(ensemble.predictions(path, "val", imgsz, "0", faster_rcnn=fr), w), imgsz))
c = ensemble.predictions(NEW, "val", 1152, "0")
l = ensemble.predictions(LOC, "val", 1344, "0") if LOC.exists() else None
truth = ensemble.labels()

print("base7", round(evaluate(items, truth, 0.75)[0], 5))
print("base7+cont39", round(evaluate(items + [(scaled(c, 1.0), 1152)], truth, 0.75)[0], 5))
if l is not None:
    print("base7+cont39+1344", round(evaluate(items + [(scaled(c, 1.0), 1152), (scaled(l, 1.0), 1344)], truth, 0.75)[0], 5))
    print("base7+1344only", round(evaluate(items + [(scaled(l, 1.0), 1344)], truth, 0.75)[0], 5))
