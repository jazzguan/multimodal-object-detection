"""Cloud-side warm-start trainer: fine-tune a checkpoint at a new imgsz.

Usage: python train_init.py --init work/ep22.pt --imgsz 1536 --epochs 22 --batch 4 --name cloud-26m-1536-ft-v1
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "baseline"))
sys.path.insert(0, str(ROOT))


def pick_data():
    for cand in ("work/ds/data.yaml", "work/splits/data.yaml", "work/data.yaml"):
        if (ROOT / cand).exists():
            return str(ROOT / cand)
    raise SystemExit("no data.yaml found")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--imgsz", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--name", required=True)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--cache", default="ram")
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    from ultralytics import YOLO

    data = pick_data()
    print(f"data={data} init={args.init} imgsz={args.imgsz}", flush=True)
    model = YOLO(args.init)
    model.train(
        data=data,
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        workers=args.workers,
        cache=args.cache,
        device=args.device,
        patience=args.patience,
        project=str(ROOT / "work/runs"),
        name=args.name,
        exist_ok=True,
        pretrained=True,
        val=True,
        plots=False,
    )


if __name__ == "__main__":
    main()
