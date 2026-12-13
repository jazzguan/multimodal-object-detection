"""Compile validation dashboards, paired scene intervals, shortlist gates and top-15 changes."""
import subprocess
import sys

import numpy as np

from cp20_area_validate import OUT
from run_cp20_cross import read_json, save

FIELDS = ("map50_95","noTri","map50","map75","common9","gt_weighted","360p","1080p","small_ap75","light_ap","sign_ap75")


def fmt(x):
    return "—" if x is None else f"{100*x:.3f}"


def table(head):
    return ["| " + " | ".join(head) + " |", "|" + "---|"*len(head)]


def row(fields):
    return "| " + " | ".join(map(str,fields)) + " |"


def main():
    subprocess.run([sys.executable,"-B","-m","pytest","-q","-o","python_files=test_*.py"],check=True)
    report = ["# CP20 后置面积重排", "",
              "指标以百分数表示，差值和区间以百分点表示。无真值的类或空分辨率子集记为 —。"
              "固定既有 top-100，对归一化宽高使用 (clamp(w×h, 0.0001, 0.25)/0.25)^α，乘置信度后稳定降序。"
              "在 Test1000 上只执行固定参数推理、来源追踪及格式审计。", "",
              "400 图来自 Train2000 Fold 0 的 310 个场景。每次留一场景折，以其余四折合并的 mAP 选择 α，"
              "同分取网格中首个。另列四个内折 AP 算术平均的敏感性分析。成对区间使用相同的 1,000 次整场景重抽样，种子 20。"
              "77/29 是重叠的固定配方诊断子集。400 图融合沿用历史 #40 校准缓存，外折隔离仅针对后置 α。", ""]
    records = {}
    gates = {}
    for tag in ("vlm","400","77","29","36","cp18"):
        data = read_json(OUT/(tag+"-validation.json"))
        records[tag] = data
        if "nested" in data:
            pooled = read_json(OUT/(tag+"-pooled.json"))
            mean = read_json(OUT/(tag+"-cv.json"))
            data["nested-mean"] = data.pop("nested")
            data["nested-pooled"] = pooled
            report += [f"**{tag} 外折 α**　合并 AP {pooled['choices']}；内折 AP 均值 {mean['choices']}。", ""]
        report += [f"## {tag} 验证", "", *table(["α",*FIELDS,"ΔmAP","配对 95% CI"]),]
        base = data["0.0"]["metrics"]
        for key,d in data.items():
            m = d["metrics"]
            report.append(row([key,*[fmt(m[k]) for k in FIELDS],fmt(m["map50_95"]-base["map50_95"]),
                               " ~ ".join(map(fmt,d["ci95"]))]))
        report += ["", "逐类 AP 变化（百分点）", "", *table(["α", *map(str,range(12))])]
        for key,d in data.items():
            per = d["metrics"]["per_class"]
            report.append(row([key,*[fmt(None if per[str(i)] is None else per[str(i)]["ap"]-base["per_class"][str(i)]["ap"])
                                     for i in range(12)]]))
        report.append("")
    ref36 = records["36"]["0.0"]["metrics"]["map50_95"]
    report += ["## 两路候选对 #36", "", *table(["输入","嵌套 ΔmAP","配对 95% CI","达到发布条件"])]
    for tag in ("400","36"):
        m = records[tag]["nested-pooled"]["metrics"]
        diff = m["map50_95"]-ref36
        draws = np.load(OUT/(tag+"-pooled-draws.npy"))[1] - np.load(OUT/"36-pooled-draws.npy")[0]
        bounds = np.percentile(draws,[2.5,97.5])
        passes = diff>=.004 and bounds[0]>0 and m["small_ap75"]>=.23 and m["360p"]>=.565 and m["light_ap"]>=.54
        report.append(row([tag,fmt(diff)," ~ ".join(map(fmt,bounds)),str(passes)]))
    report += ["", "## 选型与机理", "",
               "纯 VLM 合并 AP 选型五折一致。#40 两路的外折中位数为 0.08。0.05 在 400/77/29 图上均取得正增益，"
               "0.06 在三组上有更高的点估计，但 400 图 AP50、light AP 回撤更多。按预设保护条件审计 0.05。"
               "29 图配对区间跨零。CP18a 使用已归档 cut=0.03、跨类抑制和 top-100，与纯 VLM 呈相反趋势。"
               "这些排序结果与置信度缺少定位质量信息的解释一致；损失函数的因果作用未单独隔离。",""]
    for tag in ("cp20j","cp20k"):
        audit = read_json(OUT/tag/"audit.json")
        assert audit["identity_txt"] == 1000 and audit["after"]["boxes"]==audit["before"]["boxes"]
        if tag=="cp20j":
            d=records["vlm"]["nested-pooled"]
            m=d["metrics"]
            validation = d["choices"].count(.2)>=3 and m["small_ap75"]>=.21 and m["light_ap"]>=.518 and m["360p"]>=.533 and d["ci95"][0]>0
        else:
            def gain(split, field):
                d = records[split]
                return d["0.05"]["metrics"][field]-d["0.0"]["metrics"][field]
            validation = (all(records[k]["0.05"]["ci95"][0]>0 and gain(k,"light_ap")>-.005 for k in ("400","77"))
                          and gain("77","noTri")>.005 and gain("29","map50_95")>.003
                          and records["400"]["nested-pooled"]["metrics"]["map50_95"]>records["400"]["0.0"]["metrics"]["map50_95"])
        gates[tag] = dict(G1_size_format=audit["size_pass"], G2_scores=0<audit["after"]["min_score"]<=audit["after"]["max_score"]<=1,
                          G3_rare=audit["new_single"]==0,G4_tests=True,G5_validation=bool(validation),G6_identity=True)
        report += [f"## {tag} Test1000", "", f"{audit['bytes']} bytes　SHA-256 `{audit['sha256']}`",
                   "",row(gates[tag]),row(["---"]*6),row(gates[tag].values()),"",
                   "原包与重建包 1,000 项 TXT 逐字节一致。最终包回读核对框数、坐标多重集合与每框新分，CRC、文件名和数值范围通过。",
                   "",*table(["分布",*audit["after"]])]
        for k in ("before","after"):
            report.append(row([k,*[f"{v:.8g}" for v in audit[k].values()]]))
        report += ["",f"新增异常单源 {audit['new_single']}。纯 VLM 来源按融合原子计；三路记录实际聚类来源，"
                   "异常按历史阈值 raw VLM <0.01 且 TM <0.10 判定（同类 IoU ≥0.5）。","",
                   *table(["类别","图像","框序号(0起)","旧名次","新名次","原分","新分","归一化 xywh","实际支持","原始支持分","新增异常"])]
        for cls,items in audit["rare"].items():
            for r in items:
                report.append(row([cls,r["stem"],r["baseline_index"],r["old_rank"] or "—",r["new_rank"] or "—",
                                   r["before"],r["after"],r["xywh"],", ".join(r["sources"]),r.get("raw_support",{}),r["new_single"]]))
        report.append("")
    report += ["## 复现", "", "在 wevis/src 根目录用 CPU Python 依次执行。", "", "```powershell",
               "foreach ($s in 'vlm','400','77','29','36','cp18') { python -B cp20_area_validate.py $s }",
               "foreach ($s in 'vlm','400','36') { python -B cp20_area_validate.py $s --pooled }",
               "foreach ($s in 'cp20j','cp20k') { python -B cp20_area_package.py $s }",
               "python -B cp20_area_report.py", "```",""]
    save(OUT/"gates.json", gates)
    (OUT/"report.md").write_text("\n".join(report), encoding="utf8")


if __name__ == "__main__":
    main()
