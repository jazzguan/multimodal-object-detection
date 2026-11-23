"""Compare 'replace 26m@960' vs 'add member' for a new 26m checkpoint on val.

Only the official training split is used (val 400). Prints every combination so
the choice can be made from numbers rather than intuition.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import ensemble
from auto_pipeline import BASE_MEMBERS, BASE_VAL, evaluate, load_members, scaled
from competition import WORK

CANDIDATES = [
    ("cloud26m1152_ep41", WORK / "checkpoints/cloud-yolo26m-1152-2201-best.pt", 1152),
    ("local26m1152_ft", WORK / "runs/local-26m-1152-ft-v1/weights/best.pt", 1152),
]


def main() -> None:
    truth = ensemble.labels()
    base = load_members("val", "cpu")
    print("base7 iou0.75:", round(BASE_VAL, 5), flush=True)

    for tag, path, imgsz in CANDIDATES:
        if not path.is_file():
            print("missing", path, flush=True)
            continue
        pred = ensemble.predictions(path, "val", imgsz, "0")
        ap, _ = ensemble.average_precision(pred, truth)
        print(f"\n== {tag}: single AP {ap:.5f}", flush=True)

        for weight in (1.0, 0.9):
            for iou in (0.70, 0.75, 0.78):
                # replace the 26m@960 member
                items = [base[t] for t in base if t != "26m960"]
                items.append((scaled(pred, weight), imgsz))
                ap_r, _ = evaluate(items, truth, iou)
                # add as 8th member
                ap_p, _ = evaluate([base[t] for t in base] + [(scaled(pred, weight), imgsz)], truth, iou)
                print(f"w{weight} iou{iou}: replace={ap_r:.5f} plus={ap_p:.5f}", flush=True)


if __name__ == "__main__":
    main()
