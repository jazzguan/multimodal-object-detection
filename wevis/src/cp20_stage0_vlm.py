"""Replay locked CP16a view weights and verify paired scene-level validation."""
from pathlib import Path
import numpy as np
from cp16a_replay import replay
from run_cp20_cross import REG, STUDY, context, knots, aligned, read_json, save
from import_module import stats
from pool_metrics import dashboard, bootstrap
from cp20_cp18a_3fold import quantize_and_package

ROOT = Path("runs/cp20-stage0")
BASE = STUDY / "a1flat-xtm"


def main():
    _, scenes, sizes, gt = context()
    reference = stats(read_json(REG/"vlm_cp16a_a1flat/test1000.json"),sizes["Test1000"])
    metrics = {}
    base = read_json(REG/"vlm_cp16a_a1flat/fold0_val.json")
    assert len(base) == 400
    metrics["baseline"] = dashboard(base, gt, sizes["Train2000"])
    for split, key in (("val", "fold0_val400"), ("test", "test1000")):
        preds, _, _ = replay(split, ["A1_v2a", "A1_split"])
        for tag, pred in preds.items():
            folder = ROOT / ("vlm_v2a" if tag=="A1_v2a" else "vlm_v2a_split")
            folder.mkdir(parents=True,exist_ok=True)
            save(folder/(key+".json"), pred)
            assert len(pred) == (400 if split=="val" else 1000)
            if split=="val":
                metrics[tag] = dashboard(pred,gt,sizes["Train2000"])
            else:
                quantize_and_package(folder.resolve(),pred,sizes["Test1000"],reference)
        print(key, flush=True)
    primary, split = metrics["A1_v2a"], metrics["A1_split"]
    adopt = (split["map50_95"] >= primary["map50_95"]+.0025 and split["small_ap75"] >= .205
             and split["light_ap"] >= .517 and read_json(ROOT/"vlm_v2a_split/test-audit.json")["versus_anchor"]["passed"])
    selected = "vlm_v2a_split" if adopt else "vlm_v2a"
    sets = read_json(BASE/"ablation-doubleblind.json")["stems"]["all_double_blind"]
    base_draws = np.array(bootstrap(base,gt,scenes,return_draws=True))
    for tag, variant in (("vlm_v2a","A1_v2a"),("vlm_v2a_split","A1_split")):
        dest = ROOT/(tag+"_cp9")
        dest.mkdir(exist_ok=True)
        quantiles = {}
        for key, part in (("fold0_val400","val"),("test1000","test")):
            pred = read_json(ROOT/tag/(key+".json"))
            fit = sorted(set(pred)-set(sets)) if part=="val" else sorted(pred)
            target = read_json(BASE/"quantile-audit.json")[part]["target"]
            source = knots(pred,fit)
            mapped = aligned(pred,sorted(pred),source,target)
            error = max(abs(knots(mapped,fit)-target))
            if error >= 1e-3:
                raise ValueError(f"{tag} {part} alignment error {error}")
            quantiles[part] = dict(source=source.tolist(),target=target,fit=len(fit),max_error=error)
            save(dest/(key+".json"),mapped)
        pred = read_json(ROOT/tag/"fold0_val400.json")
        draws = np.array(bootstrap(pred,gt,scenes,return_draws=True))-base_draws
        report = dict(count=400,metrics=metrics[variant],variants=metrics,
                      selected=selected,variant=tag,paired_delta_ci95=np.percentile(draws,[2.5,97.5]).tolist(),
                      quantiles=quantiles,audit_anchor="vlm_cp16a_a1flat")
        save(ROOT/tag/"val-400.json",report)
        if tag == selected:
            save(ROOT/"vlm-selection.json",report)
    print("Selected",selected,flush=True)


if __name__ == "__main__":
    main()
