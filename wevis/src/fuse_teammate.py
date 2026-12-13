"""Fuse WeVisOne-VL (CP9) and teammate dedicated-detector predictions via score-aligned WBF."""
import argparse
import hashlib
import json
import math
import re
import zipfile
from pathlib import Path

import numpy as np

from metrics import evaluate_map

NUM_CLASSES = 12


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def load_zip_predictions(path: Path) -> dict[str, list[list[float]]]:
    preds: dict[str, list[list[float]]] = {}
    with zipfile.ZipFile(path) as zf:
        for name in zf.namelist():
            if name.endswith("/"):
                continue
            stem = Path(name).stem
            rows = []
            for line in zf.read(name).decode("utf-8-sig").splitlines():
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) != 6:
                    raise ValueError(f"Expected 6 columns in {path}:{name}, got {len(parts)}")
                cls = int(float(parts[0]))
                cx, cy, w, h, score = map(float, parts[1:6])
                rows.append([cls, cx, cy, w, h, score])
            preds[stem] = rows
    return preds


def load_json_auto(path: Path):
    raw = path.read_bytes()
    enc = "utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
    return json.loads(raw.decode(enc))


def load_val_json(path: Path, box_format: str) -> dict[str, list[list[float]]]:
    data = load_json_auto(path)
    out = {}
    for stem, rows in data.items():
        if box_format == "xyxy":
            out[stem] = [[int(c), (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1, float(s)]
                         for c, x1, y1, x2, y2, s in rows]
        else:
            out[stem] = [[int(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5])]
                         for r in rows]
    return out


def read_gt(path: Path) -> np.ndarray:
    rows = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        c = int(float(parts[0]))
        x, y, w, h = map(float, parts[1:5])
        x1, y1 = max(0.0, x - w / 2), max(0.0, y - h / 2)
        x2, y2 = min(1.0, x + w / 2), min(1.0, y + h / 2)
        if 0 <= c < NUM_CLASSES and x2 > x1 and y2 > y1:
            rows.append([c, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1])
    return np.asarray(rows, dtype=np.float64).reshape(-1, 5)


def fuse_pair(
    vlm_boxes: list[list[float]],
    det_boxes: list[list[float]],
    *,
    vlm_scale: float = 2.2,
    w_vlm: float = 1.5,
    w_det: float = 1.0,
    iou_thr: float = 0.65,
    det_min_conf: float = 0.0,
    box_det_mult: float = 1.0,
    det_pow: float = 1.0,
    consensus_mult: float = 1.0,
    area_coordinates: bool = False,
) -> list[list[float]]:
    """Score-aligned, full-weight-normalized WBF with optional decoupled box-coordinate weighting."""
    v_rows = [
        [int(b[0]), float(b[1]), float(b[2]), float(b[3]), float(b[4]), min(1.0, float(b[5]) * vlm_scale)]
        for b in vlm_boxes
    ]
    d_rows = [
        [int(b[0]), float(b[1]), float(b[2]), float(b[3]), float(b[4]), min(1.0, float(b[5]) ** det_pow)]
        for b in det_boxes
        if float(b[5]) >= det_min_conf
    ]
    sources = ((v_rows, w_vlm, 0, 1.0), (d_rows, w_det, 1, box_det_mult))
    total_w = w_vlm + w_det
    fused = []
    for cls in range(NUM_CLASSES):
        ranked = [(r, w, k, bm) for rows, w, k, bm in sources for r in rows if r[0] == cls]
        ranked.sort(key=lambda t: -t[0][5] * t[1])
        clusters = []
        for row, w, src, bm in ranked:
            xywh = np.asarray(row[1:5], dtype=np.float64)
            best = None
            best_iou = iou_thr
            for cluster in clusters:
                if src in cluster["sources"]:
                    continue
                ref = cluster["box"]
                lo = np.maximum(xywh[:2] - xywh[2:] / 2, ref[:2] - ref[2:] / 2)
                hi = np.minimum(xywh[:2] + xywh[2:] / 2, ref[:2] + ref[2:] / 2)
                inter = float(np.maximum(0.0, hi - lo).prod())
                union = float(xywh[2:].prod() + ref[2:].prod() - inter)
                iou = inter / union if union > 0 else 0.0
                if iou >= best_iou:
                    best_iou = iou
                    best = cluster
            score = w * row[5]
            bmass = score * bm
            if score <= 0:
                continue
            if best is None:
                clusters.append(dict(box=xywh, smass=score, bmass=bmass, sources={src}))
            else:
                prior_mass = best["bmass"]
                if area_coordinates:
                    vlm_box = xywh if src == 0 else best["box"]
                    multiplier = 1.5 if cls != 8 and vlm_box[2] * vlm_box[3] <= .01 else .9
                    if src == 1:
                        bmass *= multiplier
                    else:
                        prior_mass *= multiplier
                best["box"] = (best["box"] * prior_mass + xywh * bmass) / (prior_mass + bmass)
                best["smass"] += score
                best["bmass"] = prior_mass + bmass
                best["sources"].add(src)
        for c in clusters:
            fused.append([cls, *c["box"].tolist(), min(1.0, c["smass"] / total_w * (consensus_mult if len(c["sources"]) == 2 else 1.0))])

    fused.sort(key=lambda r: -r[5])
    out = []
    for cls, x, y, w, h, sc in fused:
        left, right = max(0.0, x - w / 2), min(1.0, x + w / 2)
        top, bottom = max(0.0, y - h / 2), min(1.0, y + h / 2)
        if right > left and bottom > top and 0.0 <= sc <= 1.0 and math.isfinite(sc):
            out.append([cls, (left + right) / 2, (top + bottom) / 2, right - left, bottom - top, sc])
        if len(out) == 100:
            break
    return out


def write_and_verify_zip(
    preds: dict[str, list[list[float]]],
    official_stems: list[str],
    output: Path,
) -> dict:
    if set(preds) != set(official_stems) or len(official_stems) != 1000:
        raise ValueError(f"Expected 1000 exact official Test1000 stems, got {len(preds)} vs {len(official_stems)}")
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(".tmp.zip")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for stem in sorted(official_stems):
            rows = sorted(preds[stem], key=lambda r: -r[5])[:100]
            lines = [f"{int(c)} {x:.6f} {y:.6f} {w:.6f} {h:.6f} {s:.6f}" for c, x, y, w, h, s in rows]
            zf.writestr(f"{stem}.txt", "\n".join(lines))
    tmp.replace(output)

    # Independent read-back verification
    expected_files = {f"{stem}.txt" for stem in official_stems}
    total_boxes = empty_images = max_boxes = 0
    counts = []
    with zipfile.ZipFile(output) as zf:
        if zf.testzip() is not None:
            raise ValueError("ZIP CRC check failed")
        names = set(zf.namelist())
        if names != expected_files:
            raise ValueError(f"ZIP file set mismatch: {len(names)} vs {len(expected_files)}")
        for name in sorted(names):
            raw = zf.read(name).decode("utf-8")
            lines = [l for l in raw.splitlines() if l.strip()]
            n = len(lines)
            if n > 100:
                raise ValueError(f"{name} exceeds 100 boxes: {n}")
            if n == 0:
                empty_images += 1
            counts.append(n)
            max_boxes = max(max_boxes, n)
            total_boxes += n
            prev_s = 1.01
            for line in lines:
                parts = line.split()
                if len(parts) != 6:
                    raise ValueError(f"Malformed line in {name}: {line}")
                c = int(parts[0])
                cx, cy, w, h, s = map(float, parts[1:6])
                if not (0 <= c < NUM_CLASSES and 0 <= cx <= 1 and 0 <= cy <= 1 and 0 < w <= 1 and 0 < h <= 1 and 0 <= s <= 1):
                    raise ValueError(f"Out-of-range value in {name}: {line}")
                if s > prev_s + 1e-6:
                    raise ValueError(f"Unsorted confidence in {name}")
                prev_s = s
    arr = np.asarray(counts)
    return dict(
        zip_path=str(output),
        zip_bytes=output.stat().st_size,
        zip_sha256=sha256_file(output),
        files=len(expected_files),
        total_boxes=total_boxes,
        mean_boxes=round(total_boxes / len(expected_files), 3),
        median_boxes=float(np.median(arr)),
        p95_boxes=float(np.percentile(arr, 95)),
        max_boxes=max_boxes,
        empty_images=empty_images,
        invalid_rows=0,
    )


def evaluate_double_blind(
    vlm_val_path: Path,
    det_val_path: Path,
    det_train_split: Path,
    label_dir: Path,
    *,
    vlm_scale: float,
    w_vlm: float,
    w_det: float,
    iou_thr: float,
    det_min_conf: float,
    box_det_mult: float,
    det_pow: float,
    vlm_val_key: str | None = None,
) -> dict:
    raw_vlm = load_json_auto(vlm_val_path)
    if vlm_val_key:
        raw_vlm = raw_vlm[vlm_val_key]
    vlm = {
        stem: [[int(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5])] for r in rows]
        for stem, rows in raw_vlm.items()
    }
    det = load_val_json(det_val_path, "xyxy")
    common = sorted(set(vlm) & set(det))

    tr_stems = {Path(l.strip()).stem for l in det_train_split.read_text(encoding="utf-8").splitlines() if l.strip()}
    def prefix(stem):
        m = re.match(r"^(.+?)_\d+$", stem)
        return m.group(1) if m else None
    tr_pref = {prefix(s) for s in tr_stems if prefix(s)}
    tr_num = {int(s) for s in tr_stems if s.isdigit()}
    def unleaked(stem):
        p = prefix(stem)
        if p is not None:
            return p not in tr_pref
        if stem.isdigit():
            n = int(stem)
            return not any((n + d) in tr_num for d in range(-5, 6))
        return True

    unleaked_common = [s for s in common if unleaked(s)]
    out = {}
    for tag, subset in (("unleaked_double_blind", unleaked_common), ("all_double_blind", common)):
        gts = [read_gt(label_dir / f"{k}.txt") for k in subset]
        m_vlm = evaluate_map([vlm[k] for k in subset], gts)
        m_det = evaluate_map([det[k] for k in subset], gts)
        fused = [
            fuse_pair(vlm[k], det[k], vlm_scale=vlm_scale, w_vlm=w_vlm, w_det=w_det,
                      iou_thr=iou_thr, det_min_conf=det_min_conf,
                      box_det_mult=box_det_mult, det_pow=det_pow)
            for k in subset
        ]
        m_fused = evaluate_map(fused, gts)
        out[tag] = dict(
            images=len(subset),
            gt_boxes=int(sum(len(g) for g in gts)),
            vlm=m_vlm,
            det=m_det,
            fused=m_fused,
        )
    return out


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--vlm-zip", type=Path, required=True)
    cli.add_argument("--det-zip", type=Path, required=True)
    cli.add_argument("--test-visible", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--summary", type=Path, required=True)
    cli.add_argument("--vlm-scale", type=float, default=2.2)
    cli.add_argument("--w-vlm", type=float, default=1.5)
    cli.add_argument("--w-det", type=float, default=1.0)
    cli.add_argument("--iou-thr", type=float, default=0.65)
    cli.add_argument("--det-min-conf", type=float, default=0.0)
    cli.add_argument("--box-det-mult", type=float, default=1.0)
    cli.add_argument("--det-pow", type=float, default=1.0)
    cli.add_argument("--vlm-val", type=Path)
    cli.add_argument("--vlm-val-key", type=str)
    cli.add_argument("--det-val", type=Path)
    cli.add_argument("--det-train-split", type=Path)
    cli.add_argument("--label-dir", type=Path)
    cli.add_argument("--val-report", type=Path)
    args = cli.parse_args()

    official_stems = sorted(
        p.stem for p in args.test_visible.iterdir()
        if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg")
    )
    vlm_preds = load_zip_predictions(args.vlm_zip)
    det_preds = load_zip_predictions(args.det_zip)
    if set(vlm_preds) != set(official_stems) or set(det_preds) != set(official_stems):
        raise ValueError("Input ZIP stems do not match official Test1000")

    fused_test = {
        stem: fuse_pair(
            vlm_preds[stem], det_preds[stem],
            vlm_scale=args.vlm_scale, w_vlm=args.w_vlm, w_det=args.w_det,
            iou_thr=args.iou_thr, det_min_conf=args.det_min_conf,
            box_det_mult=args.box_det_mult, det_pow=args.det_pow,
        )
        for stem in official_stems
    }
    zip_stats = write_and_verify_zip(fused_test, official_stems, args.output)
    summary = dict(
        params=dict(
            vlm_scale=args.vlm_scale,
            w_vlm=args.w_vlm,
            w_det=args.w_det,
            iou_thr=args.iou_thr,
            det_min_conf=args.det_min_conf,
            box_det_mult=args.box_det_mult,
            det_pow=args.det_pow,
            norm_mode="all",
        ),
        inputs=dict(
            vlm_zip=str(args.vlm_zip),
            vlm_sha256=sha256_file(args.vlm_zip),
            det_zip=str(args.det_zip),
            det_sha256=sha256_file(args.det_zip),
        ),
        output=zip_stats,
    )
    if args.vlm_val and args.det_val and args.det_train_split and args.label_dir:
        val_metrics = evaluate_double_blind(
            args.vlm_val, args.det_val, args.det_train_split, args.label_dir,
            vlm_scale=args.vlm_scale, w_vlm=args.w_vlm, w_det=args.w_det,
            iou_thr=args.iou_thr, det_min_conf=args.det_min_conf,
            box_det_mult=args.box_det_mult, det_pow=args.det_pow,
            vlm_val_key=args.vlm_val_key,
        )
        if args.val_report:
            args.val_report.parent.mkdir(parents=True, exist_ok=True)
            args.val_report.write_text(json.dumps(val_metrics, indent=2, ensure_ascii=False), encoding="utf-8")
        summary["double_blind_val"] = {
            k: dict(
                images=v["images"],
                gt_boxes=v["gt_boxes"],
                vlm_map=round(v["vlm"]["map50_95"] * 100, 2),
                det_map=round(v["det"]["map50_95"] * 100, 2),
                fused_map50=round(v["fused"]["map50"] * 100, 2),
                fused_map75=round(v["fused"]["map75"] * 100, 2),
                fused_map=round(v["fused"]["map50_95"] * 100, 2),
            )
            for k, v in val_metrics.items()
        }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
