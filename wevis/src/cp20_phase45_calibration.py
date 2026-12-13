"""Phase 4.5 controlled calibration builds with 6 release checks."""
import os
from pathlib import Path
from zipfile import ZipFile
import numpy as np

from run_cp20_cross import OUT, STUDY, context, load, read_json, save, pack, fuse, unpack, aligned, map_on
from pool_metrics import dashboard, bootstrap
from fuse_teammate import write_and_verify_zip, fuse_pair, load_val_json
from import_module import stats, predictions
from eval_module_pool import audit

P45 = Path("runs/cp20-phase45")


def iou_xywh(a, b):
    ax1, ay1, ax2, ay2 = a[1] - a[3] / 2, a[2] - a[4] / 2, a[1] + a[3] / 2, a[2] + a[4] / 2
    bx1, by1, bx2, by2 = b[1] - b[3] / 2, b[2] - b[4] / 2, b[1] + b[3] / 2, b[2] + b[4] / 2
    ix1, iy1, ix2, iy2 = max(ax1, bx1), max(ay1, by1), min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    return inter / (a[3] * a[4] + b[3] * b[4] - inter + 1e-12)


def xclass_suppress(source, ids, iou_thr=0.95, ratio=0.75, scale=0.3, min_hi=0.15):
    """Soft-suppress same-query cross-class ghost emissions ONCE per box (e.g. car -> tricycle at IoU>=0.95)."""
    out = {}
    suppressed = 0
    for n in ids:
        raw = sorted(source[n], key=lambda x: -x[5])
        rows = []
        for j, lo in enumerate(raw):
            r = list(lo)
            hit = False
            for i in range(j):
                hi = raw[i]
                if hi[5] < min_hi:
                    break
                if int(lo[0]) != int(hi[0]) and lo[5] < ratio * hi[5] and iou_xywh(hi, lo) >= iou_thr:
                    hit = True
                    break
            if hit:
                r[5] *= scale
                suppressed += 1
            rows.append(r)
        rows.sort(key=lambda x: -x[5])
        out[n] = rows
    return out, suppressed


def power_filter(source, ids, dp=1.0, cut=0.0):
    return {
        n: [[int(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5] ** dp)]
            for r in source[n] if r[5] >= cut]
        for n in ids
    }


def quantize_and_package(tag, pred, sizes, ref):
    clean = {}
    for n, rows in pred.items():
        qrows = []
        for r in sorted(rows, key=lambda x: -x[5])[:100]:
            rr = [int(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5])]
            for axis in (1, 2):
                center = round(rr[axis] * 1e6)
                extent = max(1, round(rr[axis + 2] * 1e6))
                center = max(1, min(999999, center))
                rr[axis] = center / 1e6
                rr[axis + 2] = min(extent, 2 * min(center, 1000000 - center)) / 1e6
            if round(rr[5], 6) > 0.0:
                qrows.append(rr)
        clean[n] = qrows
    folder = P45 / tag
    folder.mkdir(parents=True, exist_ok=True)
    file = folder / "results.zip"
    report = write_and_verify_zip(clean, sorted(sizes), file)
    rows = predictions(file)
    with ZipFile(file) as z:
        assert len(z.namelist()) == 1000 and z.testzip() is None
    min_conf = min(r[5] for v in rows.values() for r in v)
    assert min_conf > 0.0
    zip_bytes = os.path.getsize(file)
    summary = stats(rows, sizes)
    vs = audit(summary, ref)
    report.update(
        crc_ok=True,
        bounds_ok=True,
        min_conf=min_conf,
        zip_bytes=zip_bytes,
        zip_mib=round(zip_bytes / 1024 / 1024, 4),
        stats=summary,
        versus_anchor=vs,
    )
    save(folder / "test-audit.json", report)
    return report, rows


def run_hard_gates(tag, pred_rows, vlm_test, tm_test, cp_test, report, is_cross=True):
    """Evaluate Neon Extra's 6 hard gates on Test1000 predictions."""
    ids = sorted(pred_rows)
    vlm_only, det_only, both_scores = [], [], []
    # Match each output box against VLM (>=0.01) and detector union (TM>=0.01 or CP>=0.04)
    for n in ids:
        vs = [r for r in vlm_test[n] if r[5] >= 0.01]
        ds = [r for r in tm_test[n] if r[5] >= 0.01] + [r for r in cp_test[n] if r[5] >= 0.04]
        for r in pred_rows[n]:
            hv = any(int(b[0]) == int(r[0]) and iou_xywh(r, b) >= 0.5 for b in vs)
            hd = any(int(b[0]) == int(r[0]) and iou_xywh(r, b) >= 0.5 for b in ds)
            if hv and hd:
                both_scores.append(r[5])
            elif hv:
                vlm_only.append(r[5])
            elif hd:
                det_only.append(r[5])

    med_v = float(np.median(vlm_only)) if vlm_only else 0.0
    med_d = float(np.median(det_only)) if det_only else 1e-9
    q99_v = float(np.quantile(vlm_only, 0.99)) if vlm_only else 0.0
    q99_d = float(np.quantile(det_only, 0.99)) if det_only else 1e-9
    vd_ratio = med_v / max(med_d, 1e-9)
    q99_ratio = q99_v / max(q99_d, 1e-9)
    d_gt_vm = float(np.mean([s > med_v for s in det_only])) if det_only else 0.0

    # Gate 3: 12-class Top-K intruder audit & rare-class Top-10/25
    total_k = 0
    intruders = 0
    rare_intruders = {}
    for c in range(12):
        n_vlm = sum(1 for n in ids for r in vlm_test[n] if int(r[0]) == c and r[5] >= 0.015)
        k_c = max(15, round(1.15 * n_vlm))
        boxes = sorted([(r[5], n, r) for n in ids for r in pred_rows[n] if int(r[0]) == c], key=lambda x: -x[0])[:k_c]
        total_k += len(boxes)
        c_intr = 0
        for rank_i, (_, n, r) in enumerate(boxes):
            in_v = any(int(b[0]) == c and b[5] >= 0.01 and iou_xywh(r, b) >= 0.5 for b in vlm_test[n])
            in_tm = any(int(b[0]) == c and b[5] >= 0.10 and iou_xywh(r, b) >= 0.5 for b in tm_test[n])
            if not in_v and not in_tm:
                intruders += 1
                if (c == 11 and rank_i < 10) or (c in (1, 7) and rank_i < 25):
                    c_intr += 1
        if c in (1, 7, 11):
            rare_intruders[c] = c_intr

    intr_rate = intruders / max(1, total_k)

    # Tricycle Top-15 table
    tri_boxes = sorted([(r[5], n, r) for n in ids for r in pred_rows[n] if int(r[0]) == 11], key=lambda x: -x[0])[:15]
    tri_table = []
    for s, n, r in tri_boxes:
        sv = max((b[5] for b in vlm_test[n] if int(b[0]) == 11 and iou_xywh(r, b) >= 0.5), default=0.0)
        st = max((b[5] for b in tm_test[n] if int(b[0]) == 11 and iou_xywh(r, b) >= 0.5), default=0.0)
        sc = max((b[5] for b in cp_test[n] if int(b[0]) == 11 and iou_xywh(r, b) >= 0.5), default=0.0)
        tri_table.append(dict(stem=n, score=round(s, 4), vlm=round(sv, 4), tm=round(st, 4), cp17a=round(sc, 4)))

    g1 = report["versus_anchor"]["passed"] and report["zip_bytes"] <= int(0.82 * 1024 * 1024)
    g2 = (vd_ratio >= 4.0) and (d_gt_vm <= 0.05) and (q99_ratio >= 1.5)
    g3 = (intr_rate <= 0.015) and (rare_intruders[11] == 0)
    result = dict(
        tag=tag,
        zip_mib=report["zip_mib"],
        mean_boxes=report["mean_boxes"],
        q50=report["stats"]["test1000_quantiles"]["q50"],
        alerts=report["versus_anchor"]["alerts"],
        med_vlm_only=round(med_v, 5),
        med_det_only=round(med_d, 5),
        vd_ratio=round(vd_ratio, 2),
        q99_ratio=round(q99_ratio, 2),
        det_gt_med_vlm=round(d_gt_vm, 4),
        topk_intruders=intruders,
        topk_total=total_k,
        topk_intruder_rate=round(intr_rate, 4),
        rare_intruders=rare_intruders,
        gates_pass=dict(g1_audit_size=g1, g2_rank_ratio=g2, g3_topk_rare=g3) if is_cross else dict(size_ok=report["zip_bytes"] <= int(0.82 * 1024 * 1024)),
        tricycle_top15=tri_table,
    )
    save(P45 / tag / "hard-gates.json", result)
    return result


def main():
    P45.mkdir(parents=True, exist_ok=True)
    folds, scenes, sizes, gt = context()
    val = load("fold0_val")
    test = load("test1000")
    val_ids = sorted(folds)
    test_ids = sorted(sizes["Test1000"])

    base = STUDY / "a1flat-xtm"
    summary = read_json(base / "results-summary.json")
    sets = read_json(base / "ablation-doubleblind.json")["stems"]
    stems77 = sets["all_double_blind"]
    stems29 = sets["unleaked_double_blind"]
    aq = read_json(base / "quantile-audit.json")
    ref = summary["audit_vs_cp14b"]["candidate"]

    # Exact #28 concave VLM -> CP9x2.2 mapping
    vlm_cp9_val = aligned(val[0], val_ids, aq["val"]["source"], aq["val"]["target"])
    vlm_cp9_test = aligned(test[0], test_ids, aq["test"]["source"], aq["test"]["target"])

    # Exact #28 anchor on 77 overlap images
    raw_tm = load_val_json(Path("../teammate/epoch1-salience-small.agreement.val(1).json"), "xyxy")
    anchor = {n: fuse_pair(vlm_cp9_val[n], raw_tm[n], iou_thr=0.70, vlm_scale=1.0, w_vlm=1.5, w_det=1.0, det_min_conf=0.01) for n in stems77}
    for s_key, ids in (("unleaked_double_blind", stems29), ("all_double_blind", stems77)):
        np.testing.assert_allclose(map_on(anchor, gt, ids)["map50_95"], summary["double_blind_val"][s_key]["fused_map"], atol=1e-5, rtol=0)

    # Apply cross-class ghost suppression to CP17a
    cp_val_xc, sup_val = xclass_suppress(val[1], val_ids, iou_thr=0.95, ratio=0.75, scale=0.3)
    cp_test_xc, sup_test = xclass_suppress(test[1], test_ids, iou_thr=0.95, ratio=0.75, scale=0.3)
    print(f"xclass_suppress: val_suppressed={sup_val}, test_suppressed={sup_test}")

    # --- BUILD A (C1): Fixed flat 3-way VLM_cp9(1.5) + TM(>=0.013, 1.0) + CP17a(xclass, dp=1.4, >=0.06, 0.5) ---
    tm_val_015 = power_filter(val[2], stems77, dp=1.0, cut=0.013)
    tm_test_015 = power_filter(test[2], test_ids, dp=1.0, cut=0.013)
    cp_val_c1 = power_filter(cp_val_xc, stems77, dp=1.4, cut=0.06)
    cp_test_c1 = power_filter(cp_test_xc, test_ids, dp=1.4, cut=0.06)

    c1_val = unpack(fuse(pack((vlm_cp9_val, tm_val_015, cp_val_c1), stems77), stems77, (1.5, 1.0, 0.5), (1.0, 1.0, 1.0), (0, 0, 0), 0.70, 1.0), stems77)
    c1_test = unpack(fuse(pack((vlm_cp9_test, tm_test_015, cp_test_c1), test_ids), test_ids, (1.5, 1.0, 0.5), (1.0, 1.0, 1.0), (0, 0, 0), 0.70, 1.0), test_ids)

    # --- BUILD B: Standalone CP17a + xclass + cut=0.04 ---
    b_val = power_filter(cp_val_xc, val_ids, dp=1.0, cut=0.04)
    b_test = power_filter(cp_test_xc, test_ids, dp=1.0, cut=0.04)

    # --- BUILD C (C5): Fixed self-trained 2-way VLM_cp9(1.8) + CP17a(xclass, dp=1.6, >=0.05, 1.0) ---
    cp_val_c5 = power_filter(cp_val_xc, val_ids, dp=1.6, cut=0.05)
    cp_test_c5 = power_filter(cp_test_xc, test_ids, dp=1.6, cut=0.05)
    c5_val = unpack(fuse(pack((vlm_cp9_val, cp_val_c5), val_ids), val_ids, (1.8, 1.0), (1.0, 1.0), (0, 0), 0.70, 1.0), val_ids)
    c5_test = unpack(fuse(pack((vlm_cp9_test, cp_test_c5), test_ids), test_ids, (1.8, 1.0), (1.0, 1.0), (0, 0), 0.70, 1.0), test_ids)

    # Evaluate double-blind + paired scene bootstrap CIs for C1 and C5
    base_d29 = np.array(bootstrap({n: anchor[n] for n in stems29}, gt, scenes, return_draws=True))
    base_d77 = np.array(bootstrap({n: anchor[n] for n in stems77}, gt, scenes, return_draws=True))

    def db_eval(pred):
        out = {}
        for s_key, ids, b_draws in (("unleaked_double_blind", stems29, base_d29), ("all_double_blind", stems77, base_d77)):
            sc = map_on(pred, gt, ids)["map50_95"]
            exp = summary["double_blind_val"][s_key]["fused_map"]
            c_draws = np.array(bootstrap({n: pred[n] for n in ids}, gt, scenes, return_draws=True))
            out[s_key] = dict(images=len(ids), fused_map=sc, delta_vs_anchor=sc - exp,
                              paired_ci95=np.percentile(c_draws - b_draws, [2.5, 97.5]).tolist())
        return out

    db_c1 = db_eval(c1_val)
    db_c5 = db_eval(c5_val)
    m_b = dashboard(b_val, gt, sizes["Train2000"])
    m_c5 = dashboard(c5_val, gt, sizes["Train2000"])

    # Package & run 6 hard gates
    rep_c1, rows_c1 = quantize_and_package("cp20c", c1_test, sizes["Test1000"], ref)
    rep_b, rows_b = quantize_and_package("cp17a", b_test, sizes["Test1000"], ref)
    rep_c5, rows_c5 = quantize_and_package("cp20d", c5_test, sizes["Test1000"], ref)

    g_c1 = run_hard_gates("cp20c", rows_c1, test[0], test[2], test[1], rep_c1, is_cross=True)
    g_b = run_hard_gates("cp17a", rows_b, test[0], test[2], test[1], rep_b, is_cross=False)
    g_c5 = run_hard_gates("cp20d", rows_c5, test[0], test[2], test[1], rep_c5, is_cross=True)

    # Save canonical validation reports for archive_checkpoint.py
    save(P45 / "cp20c/results-summary.json", dict(
        selected="C1_flat_vlmcp9_tm_cp17a",
        recipe=dict(vlm="cp9_quantile_w1.5", tm="raw_cut0.013_w1.0", cp17a="xclass_dp1.4_cut0.06_w0.5", iou=0.70, boost=1.0),
        double_blind_val=db_c1,
        hard_gates=g_c1["gates_pass"],
        test_sha256=rep_c1["zip_sha256"],
    ))
    save(P45 / "cp17a/val-400.json", dict(
        count=400,
        metrics=m_b,
        recipe=dict(model="cp17a_deimv2_l_1280_f0", tta="ms_flip_sahi", xclass=dict(iou=0.95, ratio=0.75, scale=0.3), cut=0.04),
        test_sha256=rep_b["zip_sha256"],
    ))
    save(P45 / "cp20d/val-400.json", dict(
        count=400,
        metrics=m_c5,
        double_blind_val=db_c5,
        recipe=dict(vlm="cp9_quantile_w1.8", cp17a="xclass_dp1.6_cut0.05_w1.0", iou=0.70, boost=1.0),
        hard_gates=g_c5["gates_pass"],
        test_sha256=rep_c5["zip_sha256"],
    ))

    # Print crisp summary
    print("\n=== BUILD A (cp20c / C1: 3-way VLM_cp9 + TM + CP17a) ===")
    print(f"  29={db_c1['unleaked_double_blind']['fused_map']*100:.3f} (d={db_c1['unleaked_double_blind']['delta_vs_anchor']*100:+.3f}, CI={[round(x*100,2) for x in db_c1['unleaked_double_blind']['paired_ci95']]})")
    print(f"  77={db_c1['all_double_blind']['fused_map']*100:.3f} (d={db_c1['all_double_blind']['delta_vs_anchor']*100:+.3f}, CI={[round(x*100,2) for x in db_c1['all_double_blind']['paired_ci95']]})")
    print(f"  ZIP={rep_c1['zip_bytes']:,} B ({rep_c1['zip_mib']:.3f} MiB) | boxes={rep_c1['mean_boxes']:.2f} | q50={g_c1['q50']:.4f} | alerts={g_c1['alerts']}")
    print(f"  Gates: {g_c1['gates_pass']} | V/D={g_c1['vd_ratio']}x q99={g_c1['q99_ratio']}x D>Vm={g_c1['det_gt_med_vlm']*100:.1f}% TopK_intr={g_c1['topk_intruders']}/{g_c1['topk_total']} ({g_c1['topk_intruder_rate']*100:.2f}%) rare={g_c1['rare_intruders']}")
    print(f"  SHA256={rep_c1['zip_sha256']}")
    print("  Tricycle Top-12:", [(x["stem"], x["score"], f"v={x['vlm']},t={x['tm']},c={x['cp17a']}") for x in g_c1["tricycle_top15"][:12]])

    print("\n=== BUILD B (cp17a standalone + xclass + cut=0.04) ===")
    print(f"  400 mAP={m_b['map50_95']*100:.3f} AP50={m_b['map50']*100:.3f} AP75={m_b['map75']*100:.3f} com9={m_b['common9']*100:.3f} sm75={m_b['small_ap75']*100:.3f}")
    print(f"  ZIP={rep_b['zip_bytes']:,} B ({rep_b['zip_mib']:.3f} MiB) | boxes={rep_b['mean_boxes']:.2f} | SHA256={rep_b['zip_sha256']}")

    print("\n=== BUILD C (cp20d / C5: 2-way VLM_cp9 + CP17a) ===")
    print(f"  400 mAP={m_c5['map50_95']*100:.3f} AP50={m_c5['map50']*100:.3f} AP75={m_c5['map75']*100:.3f} com9={m_c5['common9']*100:.3f} gt_w={m_c5['gt_weighted']*100:.3f} sm75={m_c5['small_ap75']*100:.3f} light={m_c5['light_ap']*100:.3f}")
    print(f"  29={db_c5['unleaked_double_blind']['fused_map']*100:.3f} (d={db_c5['unleaked_double_blind']['delta_vs_anchor']*100:+.3f})")
    print(f"  ZIP={rep_c5['zip_bytes']:,} B ({rep_c5['zip_mib']:.3f} MiB) | boxes={rep_c5['mean_boxes']:.2f} | q50={g_c5['q50']:.4f} | alerts={g_c5['alerts']}")
    print(f"  Gates: {g_c5['gates_pass']} | V/D={g_c5['vd_ratio']}x q99={g_c5['q99_ratio']}x D>Vm={g_c5['det_gt_med_vlm']*100:.1f}% TopK_intr={g_c5['topk_intruders']}/{g_c5['topk_total']} ({g_c5['topk_intruder_rate']*100:.2f}%) rare={g_c5['rare_intruders']}")
    print(f"  SHA256={rep_c5['zip_sha256']}")


if __name__ == "__main__":
    main()
