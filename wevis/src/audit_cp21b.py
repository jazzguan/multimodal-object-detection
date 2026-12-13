"""Check both official depth encodings through the training preprocessing path."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image
from augment_wevis import pseudocolor, sensor_colormaps
from compare_vlm import write_json
from run_cp16a import FOLD, read
from vision_pilot import load_views


def check(row):
    with Image.open(row["images"][2]) as im:
        kind = im.format, im.mode, im.size
    views = load_views(row["images"], 1920, 896)
    colored = pseudocolor(views)
    assert colored[0] is views[0]
    for i in (1, 2):
        values = np.asarray(views[i])
        expected = sensor_colormaps()[i-1][values]
        if i == 2:
            expected[values == 0] = 0
        assert np.array_equal(expected, np.asarray(colored[i]))
    return str(kind)


if __name__ == "__main__":
    rows = read(FOLD/"train.json") + read(FOLD/"val.json")
    with ThreadPoolExecutor(6) as pool:
        counts = Counter(pool.map(check, rows))
    print(counts)
    write_json(Path("runs/cp21b/depth.json"), counts)
