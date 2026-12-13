"""Controlled 1-variable Stage 0 build: exact #35 (0.612) recipe with #39 VLM_v2a_split (0.601), coord=(1,1,1), mask=1."""
import json
from pathlib import Path
import numpy as np

from cp20_phase45_calibration import xclass_suppress, power_filter
from cp20_cp18a_3fold import CP18A_DIR, quantize_and_package, run_hard_gates
import cp20_cp18a_3fold as m3f
from run_cp20_cross import STUDY, context, load, read_json, save, pack, fuse, unpack, map_on
from pool_metrics import bootstrap
from fuse_teammate import fuse_pair, load_val_json

OUT = Path("runs/cp20-stage0")
m3f.P46 = OUT


def main():
    folds, scenes, sizes, gt = context()
    val, test = load("fold0_val"), load("test1000")
    val_ids, test_ids = sorted(folds), sorted(sizes["Test1000"])

    base = STUDY / "a1flat-xtm"
    summary = read_json(base / "results-summary.json")
    sets = read_json(base / "ablation-doubleblind.json")["stems"]
    stems77, stems29 = sets["all_double_blind"], sets["unleaked_double_blind"]
    ref = summary["audit_vs_cp14b"]["candidate"]

    vlm_raw_val = read_json(OUT / "vlm_v2a_split/fold0_val400.json")
    vlm_raw_test = read_json(OUT / "vlm_v2a_split/test1000.json")
    vlm_cp9_val = read_json(OUT / "vlm_v2a_split_cp9/fold0_val400.json")
    vlm_cp9_test = read_json(OUT / "vlm_v2a_split_cp9/test1000.json")

    raw_tm = load_val_json(Path("../teammate/epoch1-salience-small.agreement.val(1).json"), "xyxy")
    aq = read_json(base / "quantile-audit.json")
    from run_cp20_cross import aligned
    old_vlm_cp9_val = aligned(val[0], val_ids, aq["val"]["source"], aq["val"]["target"])
    anchor = {n: fuse_pair(old_vlm_cp9_val[n], raw_tm[n], iou_thr=0.70, vlm_scale=1.0, w_vlm=1.5, w_det=1.0, det_min_conf=0.01) for n in stems77}
    base_d29 = np.array(bootstrap({n: anchor[n] for n in stems29}, gt, scenes, return_draws=True))
    base_d77 = np.array(bootstrap({n: anchor[n] for n in stems77}, gt, scenes, return_draws=True))

    cp18_val_xc, _ = xclass_suppress(json.loads((CP18A_DIR / "fold0_val400_top150.json").read_text(encoding="utf-8")), val_ids, 0.95, 0.75, 0.3, 0.15)
    cp18_3f_xc, _ = xclass_suppress(json.loads((CP18A_DIR / "test1000_3fold.json").read_text(encoding="utf-8")), test_ids, 0.95, 0.75, 0.3, 0.15)

    tm_val_013 = power_filter(val[2], stems77, dp=1.0, cut=0.013)
    tm_test_013 = power_filter(test[2], test_ids, dp=1.0, cut=0.013)
    cp_val = power_filter(cp18_val_xc, stems77, dp=1.4, cut=0.05)
    cp_test = power_filter(cp18_3f_xc, test_ids, dp=1.4, cut=0.05)

    p_val = unpack(fuse(pack((vlm_cp9_val, tm_val_013, cp_val), stems77), stems77, (1.5, 1.0, 0.5), (1.0, 1.0, 1.0), (0, 0, 0), 0.70, 1.0), stems77)
    p_test = unpack(fuse(pack((vlm_cp9_test, tm_test_013, cp_test), test_ids), test_ids, (1.5, 1.0, 0.5), (1.0, 1.0, 1.0), (0, 0, 0), 0.70, 1.0), test_ids)

    db = {}
    for s_key, ids, b_draws in (("unleaked_double_blind", stems29, base_d29), ("all_double_blind", stems77, base_d77)):
        sc = map_on(p_val, gt, ids)["map50_95"]
        exp = summary["double_blind_val"][s_key]["fused_map"]
        c_draws = np.array(bootstrap({n: p_val[n] for n in ids}, gt, scenes, return_draws=True))
        db[s_key] = dict(images=len(ids), fused_map=sc, delta_vs_anchor=sc - exp,
                          paired_ci95=np.percentile(c_draws - b_draws, [2.5, 97.5]).tolist())

    rep, rows = quantize_and_package("cp20i", p_test, sizes["Test1000"], ref)
    g = run_hard_gates("cp20i", rows, vlm_raw_test, vlm_cp9_test, test[2], cp18_3f_xc, rep, True, 1.5, 1.0, 0.5, 1.4)
    save(OUT / "cp20i/results-summary.json", dict(
        selected="cp20i_clean_vlm2a_split_exact_cp20e",
        recipe=dict(vlm="vlm_v2a_split_cp9_w1.5", tm="raw_cut0.013_w1.0", cp18a_3fold="sahi_fixed_xclass_dp1.4_cut0.05_w0.5", coord_w=(1.0, 1.0, 1.0), mask_mult="all_1.0", iou=0.70, boost=1.0),
        double_blind_val=db,
        hard_gates=g["gates_pass"],
        test_sha256=rep["zip_sha256"],
    ))
    print(
        f"cp20i: 29={db['unleaked_double_blind']['fused_map']*100:.3f} ({db['unleaked_double_blind']['delta_vs_anchor']*100:+.2f}), "
        f"77={db['all_double_blind']['fused_map']*100:.3f} ({db['all_double_blind']['delta_vs_anchor']*100:+.2f}) | "
        f"ZIP={rep['zip_bytes']:,}B ({rep['zip_mib']:.3f}MiB) boxes={rep['mean_boxes']:.2f} q50={g['q50']:.4f} | "
        f"ALL={all(g['gates_pass'].values())} {g['gates_pass']} V/D={g['vd_ratio']}x q99={g['q99_ratio']}x "
        f"D>Vm={g['det_gt_med_vlm']*100:.1f}% Vmass={g['vlm_both_mass_share']*100:.1f}% "
        f"intr={g['topk_intruders']}/{g['topk_total']} ({g['topk_intruder_rate']*100:.2f}%) rare={g['rare_intruders']}"
    )
    print("SHA256=", rep["zip_sha256"])
    print("Tri12:", [(x["stem"], x["score"], f"v={x['vlm']},t={x['tm']},c={x['cp18a3f']}") for x in g["tricycle_top15"][:12]])


if __name__ == "__main__":
    main()
