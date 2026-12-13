"""Select FP32 YOLO11x Fold 0 views and export CP20 predictions."""
from finish_cp17a import main
from phase4_gpu import idle_gpu


if __name__ == "__main__":
    with idle_gpu():
        main("b")
