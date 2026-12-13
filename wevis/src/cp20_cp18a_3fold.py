"""Phase 4.6: CP18a 3-Fold (sahi_fixed) 6-gate modular accumulation & packaging."""
import json
import os
from pathlib import Path
from zipfile import ZipFile
import numpy as np

from cp20_phase45_calibration import iou_xywh, xclass_suppress, power_filter
from run_cp20_cross import STUDY, context, load, read_json, save, pack, fuse, unpack, aligned, map_on
from pool_metrics import dashboard, bootstrap
from fuse_teammate import write_and_verify_zip, fuse_pair, load_val_json
from import_module import stats, predictions
from eval_module_pool import audit

P46 = Path("runs/cp20-cp18a-3fold")
CP18A_DIR = Path(r"runs/cp18a/sahi_fixed")


def quantize_rows(pred):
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
    return clean


def quantize_and_package(tag, pred, sizes, ref):
    clean = quantize_rows(pred)
    folder = P46 / tag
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


def run_hard_gates(tag, pred_rows, vlm_test, vlm_cal_test, tm_test, cp_test, report, is_cross=True, w_vlm=1.5, w_tm=1.0, w_cp=0.5, dp_cp=1.4):
    """Evaluate all 6 Neon Extra hard gates including VLM BOTH-box mass share."""
    result = rank_gates(pred_rows, vlm_test, vlm_cal_test, tm_test, cp_test, w_vlm, w_tm, w_cp, dp_cp)
    g1 = report["versus_anchor"]["passed"] and report["zip_bytes"] <= int(0.82 * 1024 * 1024)
    result.update(tag=tag, zip_mib=report["zip_mib"], mean_boxes=report["mean_boxes"],
                  q50=report["stats"]["test1000_quantiles"]["q50"], alerts=report["versus_anchor"]["alerts"])
    if is_cross:
        result["gates_pass"]["g1_audit_size"] = g1
    else:
        result["gates_pass"] = dict(size_ok=report["zip_bytes"] <= int(0.82 * 1024 * 1024))
    save(P46 / tag / "hard-gates.json", result)
    return result


def rank_gates(pred_rows, vlm_test, vlm_cal_test, tm_test, cp_test, w_vlm=1.5, w_tm=1., w_cp=.5, dp_cp=1.4):
    ids = sorted(pred_rows)
    vlm_only, det_only, both_scores = [], [], []
    vlm_both_shares = []
    for n in ids:
        vs = [r for r in vlm_test[n] if r[5] >= 0.01]
        vc = [r for r in vlm_cal_test[n] if r[5] >= 0.01]
        ts = [r for r in tm_test[n] if r[5] >= 0.013] if w_tm > 0 else []
        cs = [r for r in cp_test[n] if r[5] >= 0.04]
        for r in pred_rows[n]:
            hv = any(int(b[0]) == int(r[0]) and iou_xywh(r, b) >= 0.5 for b in vs)
            mv_cal = max((b[5] for b in vc if int(b[0]) == int(r[0]) and iou_xywh(r, b) >= 0.5), default=0.0)
            mt = max((b[5] for b in ts if int(b[0]) == int(r[0]) and iou_xywh(r, b) >= 0.5), default=0.0)
            mc = max((b[5] for b in cs if int(b[0]) == int(r[0]) and iou_xywh(r, b) >= 0.5), default=0.0)
            hd = (mt > 0.0) or (mc > 0.0)
            if hv and hd:
                both_scores.append(r[5])
                vmass = w_vlm * mv_cal
                dmass = w_tm * mt + w_cp * (mc ** dp_cp)
                if vmass + dmass > 0:
                    vlm_both_shares.append(vmass / (vmass + dmass))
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
    vlm_share = float(np.mean(vlm_both_shares)) if vlm_both_shares else 0.0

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
        tri_table.append(dict(stem=n, score=round(s, 4), vlm=round(sv, 4), tm=round(st, 4), cp18a3f=round(sc, 4)))

    g2 = (vd_ratio >= 4.0) and (d_gt_vm <= 0.05) and (q99_ratio >= 1.5)
    g3 = (intr_rate <= 0.015) and (rare_intruders[11] == 0)
    g4 = (vlm_share >= 0.45)
    result = dict(
        med_vlm_only=round(med_v, 5),
        med_det_only=round(med_d, 5),
        vd_ratio=round(vd_ratio, 2),
        q99_ratio=round(q99_ratio, 2),
        det_gt_med_vlm=round(d_gt_vm, 4),
        vlm_both_mass_share=round(vlm_share, 4),
        topk_intruders=intruders,
        topk_total=total_k,
        topk_intruder_rate=round(intr_rate, 4),
        rare_intruders=rare_intruders,
        gates_pass=dict(g2_rank_ratio=g2, g3_topk_rare=g3, g4_vlm_mass=g4),
        tricycle_top15=tri_table,
    )
    return result


def main():
    P46.mkdir(parents=True, exist_ok=True)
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

    # Concave VLM -> CP9x2.2 mapping
    vlm_cp9_val = aligned(val[0], val_ids, aq["val"]["source"], aq["val"]["target"])
    vlm_cp9_test = aligned(test[0], test_ids, aq["test"]["source"], aq["test"]["target"])

    # Exact #28 anchor on 77 overlap images
    raw_tm = load_val_json(Path("../teammate/epoch1-salience-small.agreement.val(1).json"), "xyxy")
    anchor = {n: fuse_pair(vlm_cp9_val[n], raw_tm[n], iou_thr=0.70, vlm_scale=1.0, w_vlm=1.5, w_det=1.0, det_min_conf=0.01) for n in stems77}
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

    # Load CP18a sahi_fixed Fold 0 Val400 (top150) & 3-Fold Test1000
    cp18_val_raw = json.loads((CP18A_DIR / "fold0_val400_top150.json").read_text(encoding="utf-8"))
    cp18_3f_raw = json.loads((CP18A_DIR / "test1000_3fold.json").read_text(encoding="utf-8"))
    # One clean pass of xclass_suppress on 3-fold merged Test1000 (and Fold 0 val)
    cp18_val_xc, sup_v = xclass_suppress(cp18_val_raw, val_ids, iou_thr=0.95, ratio=0.75, scale=0.3, min_hi=0.15)
    cp18_3f_xc, sup_t = xclass_suppress(cp18_3f_raw, test_ids, iou_thr=0.95, ratio=0.75, scale=0.3, min_hi=0.15)
    print(f"CP18a sahi_fixed extra xclass_suppress: val={sup_v}, test3f={sup_t}")

    tm_val_013 = power_filter(val[2], stems77, dp=1.0, cut=0.013)
    tm_test_013 = power_filter(test[2], test_ids, dp=1.0, cut=0.013)

    # Sweep principled 3-way candidates: E0 (conservative #32 swap), E1 (unlocked 0.75), E2 (unlocked 0.90)
    print("\n=== 3-WAY CANDIDATES (VLM_cp9 + TM + CP18a_3fold) ===")
    three_way_configs = [
        ("cp20e_e0", 1.5, 1.0, 0.50, 1.40, 0.050),
        ("cp20e_w060", 1.5, 1.0, 0.60, 1.35, 0.055),
        ("cp20e_w065", 1.5, 1.0, 0.65, 1.35, 0.055),
        ("cp20e_w070", 1.5, 1.0, 0.70, 1.35, 0.055),
    ]
    for tag, wv, wt, wc, dp, cut in three_way_configs:
        cp_v = power_filter(cp18_val_xc, stems77, dp=dp, cut=cut)
        cp_t = power_filter(cp18_3f_xc, test_ids, dp=dp, cut=cut)
        p_val = unpack(fuse(pack((vlm_cp9_val, tm_val_013, cp_v), stems77), stems77, (wv, wt, wc), (1.0, 1.0, 1.0), (0, 0, 0), 0.70, 1.0), stems77)
        p_test = unpack(fuse(pack((vlm_cp9_test, tm_test_013, cp_t), test_ids), test_ids, (wv, wt, wc), (1.0, 1.0, 1.0), (0, 0, 0), 0.70, 1.0), test_ids)
        db = db_eval(p_val)
        rep, rows = quantize_and_package(tag, p_test, sizes["Test1000"], ref)
        g = run_hard_gates(tag, rows, test[0], vlm_cp9_test, test[2], cp18_3f_xc, rep, is_cross=True, w_vlm=wv, w_tm=wt, w_cp=wc, dp_cp=dp)
        all_ok = all(g["gates_pass"].values())
        save(P46 / tag / "results-summary.json", dict(
            selected=tag,
            recipe=dict(vlm=f"cp9_w{wv}", tm=f"raw_cut0.013_w{wt}", cp18a_3fold=f"sahi_fixed_xclass_dp{dp}_cut{cut}_w{wc}", iou=0.70, boost=1.0),
            double_blind_val=db,
            hard_gates=g["gates_pass"],
            test_sha256=rep["zip_sha256"],
        ))
        print(
            f"  {tag} (w={wv}:{wt}:{wc} dp={dp} cut={cut}): "
            f"29={db['unleaked_double_blind']['fused_map']*100:.3f} ({db['unleaked_double_blind']['delta_vs_anchor']*100:+.2f}), "
            f"77={db['all_double_blind']['fused_map']*100:.3f} ({db['all_double_blind']['delta_vs_anchor']*100:+.2f}) | "
            f"ZIP={rep['zip_mib']:.3f}MiB boxes={rep['mean_boxes']:.2f} q50={g['q50']:.4f} | "
            f"ALL_GATES={all_ok} {g['gates_pass']} V/D={g['vd_ratio']}x q99={g['q99_ratio']}x D>Vm={g['det_gt_med_vlm']*100:.1f}% "
            f"Vmass={g['vlm_both_mass_share']*100:.1f}% intr={g['topk_intruders']}/{g['topk_total']} ({g['topk_intruder_rate']*100:.2f}%) rare={g['rare_intruders']}"
        )
        print("    Tri10:", [(x["stem"], x["score"], f"v={x['vlm']},t={x['tm']},c={x['cp18a3f']}") for x in g["tricycle_top15"][:10]])

    # Sweep principled 2-way self-trained candidates (VLM_cp9 + CP18a_3fold, ZERO TM!)
    print("\n=== 2-WAY PURE SELF-TRAINED CANDIDATES (VLM_cp9 + CP18a_3fold) ===")
    two_way_configs = [
        ("cp20f_w10", 1.8, 1.0, 1.50, 0.045),
        ("cp20f_w12", 1.8, 1.2, 1.35, 0.040),
    ]
    for tag, wv, wc, dp, cut in two_way_configs:
        cp_v = power_filter(cp18_val_xc, val_ids, dp=dp, cut=cut)
        cp_t = power_filter(cp18_3f_xc, test_ids, dp=dp, cut=cut)
        p_val = unpack(fuse(pack((vlm_cp9_val, cp_v), val_ids), val_ids, (wv, wc), (1.0, 1.0), (0, 0), 0.70, 1.0), val_ids)
        p_test = unpack(fuse(pack((vlm_cp9_test, cp_t), test_ids), test_ids, (wv, wc), (1.0, 1.0), (0, 0), 0.70, 1.0), test_ids)
        m = dashboard(p_val, gt, sizes["Train2000"])
        db = db_eval(p_val)
        rep, rows = quantize_and_package(tag, p_test, sizes["Test1000"], ref)
        g = run_hard_gates(tag, rows, test[0], vlm_cp9_test, test[2], cp18_3f_xc, rep, is_cross=True, w_vlm=wv, w_tm=0.0, w_cp=wc, dp_cp=dp)
        all_ok = all(g["gates_pass"].values())
        save(P46 / tag / "val-400.json", dict(
            count=400,
            metrics=m,
            double_blind_val=db,
            recipe=dict(vlm=f"cp9_w{wv}", cp18a_3fold=f"sahi_fixed_xclass_dp{dp}_cut{cut}_w{wc}", iou=0.70, boost=1.0),
            hard_gates=g["gates_pass"],
            test_sha256=rep["zip_sha256"],
        ))
        print(
            f"  {tag} (w={wv}:{wc} dp={dp} cut={cut}): "
            f"400={m['map50_95']*100:.3f} AP75={m['map75']*100:.3f} com9={m['common9']*100:.3f} sm75={m['small_ap75']*100:.3f} light={m['light_ap']*100:.3f} | "
            f"29={db['unleaked_double_blind']['fused_map']*100:.3f} | "
            f"ZIP={rep['zip_mib']:.3f}MiB boxes={rep['mean_boxes']:.2f} q50={g['q50']:.4f} | "
            f"ALL_GATES={all_ok} {g['gates_pass']} V/D={g['vd_ratio']}x q99={g['q99_ratio']}x D>Vm={g['det_gt_med_vlm']*100:.1f}% "
            f"Vmass={g['vlm_both_mass_share']*100:.1f}% intr={g['topk_intruders']}/{g['topk_total']} ({g['topk_intruder_rate']*100:.2f}%) rare={g['rare_intruders']}"
        )

    # Standalone CP18a 3-fold (cut=0.030 -> compact <0.75 MiB)
    print("\n=== STANDALONE CP18a 3-FOLD (sahi_fixed + xclass + cut=0.030) ===")
    s_val = power_filter(cp18_val_xc, val_ids, dp=1.0, cut=0.030)
    s_test = power_filter(cp18_3f_xc, test_ids, dp=1.0, cut=0.030)
    m_s = dashboard(s_val, gt, sizes["Train2000"])
    rep_s, rows_s = quantize_and_package("cp18a_3f", s_test, sizes["Test1000"], ref)
    g_s = run_hard_gates("cp18a_3f", rows_s, test[0], vlm_cp9_test, test[2], cp18_3f_xc, rep_s, is_cross=False)
    save(P46 / "cp18a_3f" / "val-400.json", dict(
        count=400,
        metrics=m_s,
        three_fold_val1200_mean=round((51.8093 + 49.8542 + 54.5888) / 3, 4),
        recipe=dict(model="cp18a_deimv2_l_1280_3fold", tta="sahi_fixed", xclass=dict(iou=0.95, ratio=0.75, scale=0.3), cut=0.030),
        test_sha256=rep_s["zip_sha256"],
    ))
    print(
        f"  cp18a_3f: Fold0_400={m_s['map50_95']*100:.3f} (3-fold mean=52.084) AP75={m_s['map75']*100:.3f} | "
        f"ZIP={rep_s['zip_mib']:.3f}MiB boxes={rep_s['mean_boxes']:.2f} SHA256={rep_s['zip_sha256']}"
    )


if __name__ == "__main__":
    main()
