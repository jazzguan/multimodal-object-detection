"""Launch upstream DEIMv2 training with locally compatible image transforms."""

from pathlib import Path
import runpy
import sys

from prepare_deimv2_trial import load_upstream


if __name__ == "__main__":
    upstream = Path(__file__).resolve().parent / "external" / "DEIMv2"
    load_upstream(upstream)
    entry = upstream / "train.py"
    sys.argv[0] = str(entry)
    runpy.run_path(str(entry), run_name="__main__")
