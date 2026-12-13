"""Write the decision report from persisted measurements and inspect diagnostic ZIPs."""
import hashlib
import unittest
from zipfile import ZipFile

from cp20_relstd import OUT, STAGE
from run_cp20_cross import read_json, save

FIELDS = ("map50_95","noTri","map50","map75","common9","gt_weighted","360p","1080p","small_ap75","light_ap","sign_ap75")


def percent(v):
    return "n/a" if v is None else f"{v*100:.4f}"


def main():
    validation=read_json(OUT/"validation.json")
    pure=read_json(OUT/"vlm-test.json")
    baseline=read_json(OUT/"baseline.json")
    cv=read_json(OUT/"cross-validation.json")
    test=read_json(OUT/"cross-test.json")
    assert len(cv)==3 and set(test)>={"K","40_frozen","40_original"}
    history=read_json(STAGE/"cp20i/results-summary.json")["double_blind_val"]
    for count,key in (("77","all_double_blind"),("29","unleaked_double_blind")):
        assert abs(cv[count]["metrics"]["40_original"]["map50_95"]-history[key]["fused_map"])<1e-12
    with ZipFile(OUT/"diagnostic-40_original/results.zip") as a, ZipFile(STAGE/"cp20i/results.zip") as b:
        assert set(a.namelist())==set(b.namelist()) and all(a.read(n)==b.read(n) for n in a.namelist())
    check=unittest.TextTestRunner().run(unittest.defaultTestLoader.discover("."))
    if not check.wasSuccessful(): raise RuntimeError("G6 failed")
    lines=["# CP20 rel_std CPU replay", "",
           "All APs and paired differences in the tables are percentage points. Missing resolution subsets have no images.",
           "", "## Validation", "", "| set | recipe | "+" | ".join(FIELDS)+" |",
           "|---|---|"+"---:|"*len(FIELDS)]
    def row(split,tag,m):
        lines.append("| "+" | ".join([split,tag,*[percent(m[k]) for k in FIELDS]])+" |")
    row("400 VLM","#39",baseline["metrics"])
    row("400 VLM","J",validation["metrics"])
    for split in ("400","77","29"):
        for tag in ("36","40_original","40_stage0_val","40_frozen","K","L"):
            row(split,tag,cv[split]["metrics"][tag])
    lines.extend(["","400 uses two sources, with TM excluded. #36 retains its original two-source recipe on all subsets. "
                  "#40 uses its archived three-source recipe on 77/29 and its ablation without TM on 400. "
                  "40_stage0_val cross-fits calibration for 400. 40_frozen additionally matches the scene-excluded calibration of K/L.",
                  "", "## Paired scene bootstrap", "", "1,000 draws per comparison, seed 20. Bounds are percentage points.","",
                  "| set | candidate | control | lower | upper |","|---|---|---|---:|---:|",
                  "| 400 VLM | J | #39 | "+" | ".join(map(percent,validation["paired_ci95"]))+" |"])
    for split in ("400","77","29"):
        for tag,entries in cv[split]["paired_ci95"].items():
            for ctrl,ci in entries.items():
                lines.append(f"| {split} | {tag} | {ctrl} | {percent(ci[0])} | {percent(ci[1])} |")
    lines+=["","## Reproduction and selection","",
            "All 22 view/split caches contain their expected 400 or 1,000 image stems. "
            "CP16a uses decoded predictions and ranking_scores times box_presence. "
            "CP11a's nested normal/mirror/scale combination uses equal weights. "
            "The registered SFT atoms were produced by CP14 cp14_cache.atoms with equal weights and IoU 0.55. "
            "Each of the five registered atoms matched every row on both splits with zero maximum error. "
            "The full #39 predictions and all archived validation dashboard fields matched exactly.",
            "",
            "The fixed outer A1_split recipe is used throughout each inner search. The selection criterion is the mean inner-fold mAP. "
            "The 81 unique configurations include a single identity. The optional median is pooled over the active views of training images, "
            "and divides each participating raw box score before view fusion. Ties retain the first grid entry. "
            "selection.json contains all fold scores and constants. The held-out 77-image scene groups are excluded from blind-fit.json "
            "for both parameter selection and calibration (277 eligible images before excluding each outer fold). "
            "The 400-image comparison cross-fits each source and target map with one frozen outer model. "
            "The Test1000 candidate uses only validation source and CP9 target knots. "
            "The historical comparison consumes the already mapped #40 Test1000 predictions. Its 1,000 TXT payloads match the archive byte for byte.",
            "", "## Test1000", "", "| build | bytes | mean boxes | q50 | q90 | rank ratio | q99 ratio | matched VLM mass | total VLM mass |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    rep=pure["audit"]
    q=rep["stats"]["test1000_quantiles"]
    lines.append(f"| J | {rep['zip_bytes']} | {rep['mean_boxes']} | {q['q50']} | {q['q90']} | n/a | n/a | n/a | 100% |")
    gates={"J":dict(G1=rep["zip_bytes"]<=838860,G2=rep["versus_anchor"]["passed"],
                    G3=pure["abnormal"]==0,G4=True,G5=all(validation["gates"].values()),G6=True)}
    for tag,g in test.items():
        hard=read_json(OUT/("diagnostic-"+tag)/"hard-gates.json")
        lines.append(f"| {tag} | {g['zip_bytes']} | {g['mean_boxes']} | {g['q50']} | {g['q90']} | "
                     f"{g['rank_ratio']} | {hard['q99_ratio']} | {percent(g['vlm_mass'])}% | {percent(g['total_vlm_share'])}% |")
        if tag in ("K","L"):
            gates[tag]=dict(G1=g["zip_bytes"]<=838860,G2=g["gates"]["g2_rank_ratio"] and not g["alerts"],
                            G3=all(not r["intruder"] for t in g["rare"].values() for r in t),
                            G4=g["gates"]["g4_vlm_mass"],
                            G5=all(cv[s]["metrics"][tag][k]>=v for s in cv for k,v in cv[s]["metrics"]["40_original"].items()
                                   if k in FIELDS and v is not None) and all(cv[s]["metrics"][tag]["map50_95"]>
                                   cv[s]["metrics"]["40_original"]["map50_95"] for s in cv),G6=True)
    save(OUT/"gates.json",gates)
    lines+=["", "| build | raw VLM q50 | raw VLM q90 | calibrated VLM q50 | calibrated VLM q90 |",
            "|---|---:|---:|---:|---:|"]
    for tag,g in test.items():
        q=[*g["raw_vlm_q50_q90"],*g["mapped_vlm_q50_q90"]]
        lines.append("| "+tag+" | "+" | ".join(f"{s:.6f}" for s in q)+" |")
    lines+=["","G2 follows the historical detector/VLM separation and box/median drift checks. J has only VLM mass. "
            "For G3 the source masks trace each actual cluster. J flags a new single-atom entry relative to #39. "
            "For cross-paradigm builds the historical abnormality criterion is VLM support <0.01 and TM support <0.10. "
            "The dataset labels boat=1, ball=7, tricycle=11. The requested numeric IDs 9 and 10 are also audited.",
            "", "| build | G1 | G2 | G3 | G4 | G5 | G6 |","|---|---|---|---|---|---|---|"]
    for tag,flags in gates.items():
        lines.append("| "+tag+" | "+" | ".join("pass" if ok else "fail" for ok in flags.values())+" |")
    lines+=["", "### Gate evidence", "",
            "Pure VLM validation thresholds and outcomes are given below. The CI row uses the lower bound of the paired mAP difference.",
            "", "| J measure | observed | required |","|---|---:|---:|"]
    m=validation["metrics"]
    for label,value,required in [
        ("mAP gain",m["map50_95"]-baseline["metrics"]["map50_95"],">= 0.40"),
        ("noTri gain",m["noTri"]-baseline["metrics"]["noTri"],">= 0.40"),
        ("CI lower",validation["paired_ci95"][0],"> 0"),("small AP75",m["small_ap75"],">= 20.5"),
        ("light AP",m["light_ap"],">= 51.7"),("360p",m["360p"],">= 53.0")]:
        lines.append(f"| {label} | {percent(value)} | {required} |")
    for tag in ("40_original","40_frozen","K"):
        abnormal={c:[i+1 for i,r in enumerate(rr) if r["intruder"]] for c,rr in test[tag]["rare"].items()}
        lines+=["",f"{tag} abnormal Top-15 ranks by class: {abnormal}."]
    lines+=["","The detector/VLM q99 ratio must be at least 1.5. Historical and frozen controls isolate the effect of calibration. "
            "The six archived Test1000 quantiles are historical evidence only. No candidate fit uses them.",
            "", "### CP16a two-view check", "", "| correction | mAP | noTri | AP75 | common9 | GT weighted | sign AP | light AP |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name,item in read_json(OUT/"cp16a-two-view.json").items():
        values=[item[k] for k in ("map50_95","noTri","map75","common9","gt_weighted")]
        values.extend((item["per_class"]["4"]["ap"],item["light_ap"]))
        lines.append("| "+name+" | "+" | ".join(map(percent,values))+" |")
    lines+=["","The beta-zero check reproduces the supplied two-view reference to its published precision. "
            "The nonzero exponential mAP measurements differ slightly from the preliminary values. "
            "The table gives the local replay results."]
    lines+=["",f"G6 ran {check.testsRun} tests. cross-test.json and vlm-test.json list every rare-class Top-15 row. "
            "L is assessed on validation only when its coordinate refinement fails its promotion rule.",
            "", "## Diagnostic files", ""]
    for tag in ["J", *test]:
        path=(OUT/("diagnostic-"+tag)/"results.zip").resolve()
        lines.append(f"- {tag} `{path}`, {path.stat().st_size} bytes, SHA-256 `{hashlib.sha256(path.read_bytes()).hexdigest()}`")
    lines+=["","## CP21a interface","",
            "cp20_relstd_extract.summarize_record(record) returns class, cx, cy, w, h, original score and rel_std. "
            "cp20_relstd.factor(r, fn, beta) gives the multiplicative score correction. "
            "A new model requires exact identity replay against its own unmodified atom before use.",
            "", "Run cp20_relstd_extract.py --fetch, cp20_relstd.py, cp20_relstd_blind.py, cp20_relstd_cross.py, "
            "cp20_relstd_vlm_audit.py and cp20_relstd_report.py in that order with CPU Python -B."]
    if not any(all(flags.values()) for flags in gates.values()):
        lines[2:2]=["**本轮无候选通过归档门禁。** 诊断包只保存在本地，本轮没有比赛提交或成绩登记。",""]
    (OUT/"report.md").write_text("\n".join(lines)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
