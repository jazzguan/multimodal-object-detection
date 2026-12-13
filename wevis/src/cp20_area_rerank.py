"""Post-process a frozen top-100 normalized xywh prediction dictionary."""
import math


def rerank_area(pred, alpha, amin=1e-4, amax=0.25):
    """Return new rows, preserving input order at identity and breaking ties stably."""
    if not all(map(math.isfinite, (alpha, amin, amax))) or alpha < 0 or not 0 < amin <= amax:
        raise ValueError("Expected finite alpha >= 0 and 0 < amin <= amax")
    result = {}
    for stem, rows in pred.items():
        if len(rows) > 100:
            raise ValueError(f"{stem}: expected previously selected top-100")
        scored = []
        for row in rows:
            if len(row) != 6 or not all(map(math.isfinite, row)):
                raise ValueError(f"{stem}: invalid detection")
            cls, x, y, w, h, score = row
            if cls != int(cls) or not 0 <= cls <= 11 or not all(0 <= v <= 1 for v in (x, y, w, h)) or not 0 < score <= 1:
                raise ValueError(f"{stem}: invalid normalized detection")
            updated = score * (min(max(w*h, amin), amax) / amax) ** alpha
            if updated <= 0:
                raise ValueError(f"{stem}: confidence underflow")
            scored.append([*row[:5], updated])
        if alpha:
            scored.sort(key=lambda row: -row[5])
        result[stem] = scored
    return result
