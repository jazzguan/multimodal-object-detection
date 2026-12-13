"""Build and read back the competition archive before publishing it."""
import math
import zipfile
from pathlib import Path

from main import atomic_output


def package(names, records, destination):
    expected = {Path(name).stem + ".txt" for name in names}
    if destination.name != "results.zip" or len(expected) != 1000 or len(names) != len(expected):
        raise ValueError("Expected results.zip and 1000 distinct test stems")
    with atomic_output(destination) as temp:
        with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name, record in zip(names, records, strict=True):
                if record["name"] != name or record["parse_error"]:
                    raise ValueError(f"Missing or unparseable prediction for {name}")
                rows = sorted(zip(record["predictions"], record["ranking_scores"], strict=True),
                              key=lambda pair: -pair[1])[:100]
                lines = []
                for box, score in rows:
                    cls = box[0]
                    if not math.isfinite(cls) or cls not in range(12):
                        raise ValueError(f"Invalid class {cls} for {name}")
                    lines.append(" ".join(map(str, [int(cls), *box[1:5], score])) + "\n")
                archive.writestr(Path(name).stem + ".txt", "".join(lines))
        with zipfile.ZipFile(temp) as archive:
            if len(archive.namelist()) != 1000 or set(archive.namelist()) != expected:
                raise ValueError("Unexpected archive entries")
            for path in archive.namelist():
                lines = archive.read(path).decode("ascii").splitlines()
                if len(lines) > 100:
                    raise ValueError(path)
                for line in lines:
                    cls, x, y, w, h, conf = line.split()
                    x, y, w, h, conf = map(float, (x, y, w, h, conf))
                    if not (int(cls) in range(12) and 0 < w <= 1 and 0 < h <= 1
                            and all(math.isfinite(v) and 0 <= v <= 1 for v in (x, y, conf))
                            and min(x-w/2, y-h/2) >= -1e-9 and max(x+w/2, y+h/2) <= 1+1e-9):
                        raise ValueError(f"Invalid prediction in {path}")
