"""Frozen three-leg comparisons and Test1000 read-back audit; run after run_cp20_cross."""
from zipfile import ZipFile
import numpy as np
from run_cp20_cross import (OUT, REG, STUDY, Q, context, load, read_json, save, inputs,
                            two, unpack, pack, fuse, aligned, knots, map_on, bootstrap)
from pool_metrics import dashboard
from import_module import stats, predictions, digest
from fuse_teammate import write_and_verify_zip, fuse_pair, load_val_json
from pathlib import Path
from eval_module_pool import audit

# Clean raw-VLM + power-calibrated detector pool (fixes VLM quantile-crushing bug):
# Because VLM (a1flat) has ~11-19 boxes/img (max ~0.55) while CP17a has 100 boxes/img (max ~0.94),
# quantile-mapping VLM onto CP17a crushed 90% of VLM detections below 0.035.
# Keeping VLM raw and power-calibrating detectors (det^dp) preserves every tier's relative mass.
THREE_WAY_DP = 1.6
THREE_WAY_VW = 1.5
THREE_WAY_DET_WEIGHTS = (1.5, 1.0)  # CP17a : TM
THREE_WAY_CUT = 0.04
THREE_WAY_IOU = 0.70
THREE_WAY_BOOST = 1.12


def power_filter(src, ids, dp, cut):
    return {n: [[*r[:5], r[5] ** dp] for r in src[n] if r[5] >= cut] for n in ids}


def clean_three_hier(vlm, cp17, tm, ids, dp=THREE_WAY_DP, vw=THREE_WAY_VW,
                     det_w=THREE_WAY_DET_WEIGHTS, cut=THREE_WAY_CUT,
                     iou=THREE_WAY_IOU, boost=THREE_WAY_BOOST):
    cp_p = power_filter(cp17, ids, dp, cut)
    tm_p = power_filter(tm, ids, dp, max(0.01, cut))
    pool = unpack(fuse(pack((cp_p, tm_p), ids), ids, det_w, (1.0, 1.0), (0.0, 0.0), iou, 1.0), ids)
    return unpack(fuse(pack((vlm, pool), ids), ids, (vw, 1.0), (1.0, 1.0), (0.0, 0.0), iou, boost), ids)


def package(tag, pred, sizes, ref):
    # Quantize geometry onto the same six-decimal grid as the submission writer.
    for rows in pred.values():
        for r in rows:
            for axis in (1, 2):
                center = round(r[axis] * 1e6)
                extent = max(1, round(r[axis + 2] * 1e6))
                center = max(1, min(999999, center))
                r[axis] = center / 1e6
                r[axis + 2] = min(extent, 2 * min(center, 1000000 - center)) / 1e6
    folder = OUT / tag
    folder.mkdir(exist_ok=True)
    file = folder / "results.zip"
    report = write_and_verify_zip(pred, sorted(sizes), file)
    rows = predictions(file)
    with ZipFile(file) as z:
        assert len(z.namelist()) == 1000 and z.testzip() is None
    min_conf = min(r[5] for v in rows.values() for r in v)
    assert min_conf > 0.0, f"Zero confidence after 6-decimal rounding: {min_conf}"
    summary = stats(rows, sizes)
    report.update(crc_ok=True, bounds_ok=True, min_conf=min_conf,
                  per_image={n: len(r) for n, r in rows.items()}, stats=summary,
                  versus_anchor=audit(summary, ref))
    save(folder / "test-audit.json", report)
    return report


def main():
    folds, scenes, sizes, gt = context()
    choices = read_json(OUT / "search.json")["choices"]
    val = load("fold0_val")
    test = load("test1000")
    base = STUDY / "a1flat-xtm"
    summary = read_json(base / "results-summary.json")
    sets = read_json(base / "ablation-doubleblind.json")["stems"]
    overlap = sets["all_double_blind"]
    stems29 = sets["unleaked_double_blind"]
    stems48 = sorted(set(overlap) - set(stems29))
    assert set(overlap) == val[0].keys() & val[2].keys()
    assert len(overlap) == 77 and len(stems29) == 29

    oof2 = read_json(OUT / "2way-oof.json")
    aq = read_json(base / "quantile-audit.json")["val"]
    av = aligned(val[0], overlap, aq["source"], aq["target"])
    raw = load_val_json(Path("../teammate/epoch1-salience-small.agreement.val(1).json"), "xyxy")
    anchor = {n: fuse_pair(av[n], raw[n], iou_thr=.70, vlm_scale=1., det_min_conf=.01) for n in overlap}

    candidates = {
        "anchor": anchor,
        "2way": oof2,
        "3way_hier_16_15": clean_three_hier(val[0], val[1], val[2], overlap, dp=1.6, vw=1.5, det_w=(1.5, 1.0), cut=THREE_WAY_CUT),
        "3way_hier_18_15": clean_three_hier(val[0], val[1], val[2], overlap, dp=1.8, vw=1.5, det_w=(1.5, 1.0), cut=THREE_WAY_CUT),
        "3way_hier_16_15_eq": clean_three_hier(val[0], val[1], val[2], overlap, dp=1.6, vw=1.5, det_w=(1.0, 1.0), cut=THREE_WAY_CUT),
    }

    eval_sets = {
        "unleaked_double_blind": stems29,
        "leaked_48_diagnostic": stems48,
        "all_double_blind": overlap,
    }
    metrics = {k: {} for k in candidates}
    for s, ids in eval_sets.items():
        if s in summary["double_blind_val"]:
            expected = summary["double_blind_val"][s]["fused_map"]
            np.testing.assert_allclose(map_on(anchor, gt, ids)["map50_95"], expected, atol=.00001, rtol=0)
        else:
            expected = map_on(anchor, gt, ids)["map50_95"]
        base_draws = np.array(bootstrap({n: anchor[n] for n in ids}, gt, scenes, return_draws=True))
        for k, p in candidates.items():
            score = map_on(p, gt, ids)["map50_95"]
            entry = dict(images=len(ids), fused_map=score, delta_vs_anchor=score - expected)
            if k != "anchor":
                cand_draws = np.array(bootstrap({n: p[n] for n in ids}, gt, scenes, return_draws=True))
                entry["paired_ci95"] = np.percentile(cand_draws - base_draws, [2.5, 97.5]).tolist()
            metrics[k][s] = entry

    save(OUT / "ablation-3way.json", dict(
        selected="3way_hier_16_15",
        recipe=dict(dp=THREE_WAY_DP, vw=THREE_WAY_VW, det_weights=list(THREE_WAY_DET_WEIGHTS),
                    cut=THREE_WAY_CUT, iou=THREE_WAY_IOU, boost=THREE_WAY_BOOST),
        stems=eval_sets,
        metrics=metrics,
    ))

    test_ids = sorted(sizes["Test1000"])
    final_two = unpack(two(inputs(test, test_ids, choices[5][0], sorted(folds), val), test_ids, choices[5]), test_ids)
    final_three = clean_three_hier(test[0], test[1], test[2], test_ids)

    ref = summary["audit_vs_cp14b"]["candidate"]
    rep2 = package("2way", final_two, sizes["Test1000"], ref)
    rep3 = package("3way", final_three, sizes["Test1000"], ref)

    # Canonical val-400.json for 2way (for archive_checkpoint.py)
    ab400 = read_json(OUT / "ablation-400.json")
    save(OUT / "2way/val-400.json", dict(
        count=400,
        metrics=ab400["metrics"]["2way"],
        recipe=dict(full_choice=choices[5], fold_choices=choices[:5]),
        loo_by_remaining_leg=ab400["loo_by_remaining_leg"],
        test_sha256=rep2["zip_sha256"],
    ))
    # Canonical results-summary.json for 3way (for archive_checkpoint.py --cross-paradigm)
    save(OUT / "3way/results-summary.json", dict(
        selected="3way_hier_16_15",
        recipe=dict(dp=THREE_WAY_DP, vw=THREE_WAY_VW, det_weights=list(THREE_WAY_DET_WEIGHTS),
                    cut=THREE_WAY_CUT, iou=THREE_WAY_IOU, boost=THREE_WAY_BOOST),
        double_blind_val={
            "unleaked_double_blind": metrics["3way_hier_16_15"]["unleaked_double_blind"],
            "all_double_blind": metrics["3way_hier_16_15"]["all_double_blind"],
            "leaked_48_diagnostic": metrics["3way_hier_16_15"]["leaked_48_diagnostic"],
        },
        base_2way_val400=ab400["metrics"]["2way"]["map50_95"],
        test_sha256=rep3["zip_sha256"],
    ))
    print("2WAY SHA256:", rep2["zip_sha256"], "boxes:", rep2["mean_boxes"], "min_conf:", rep2["min_conf"])
    print("3WAY SHA256:", rep3["zip_sha256"], "boxes:", rep3["mean_boxes"], "min_conf:", rep3["min_conf"])


if __name__ == "__main__":
    main()
