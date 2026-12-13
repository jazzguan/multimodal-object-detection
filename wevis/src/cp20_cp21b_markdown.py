"""Generate the reviewer-facing tables from the machine-readable Fold 0 record."""
from cp20_cp21b import OUT, VIEWS, read_json


def pct(x):
    return "—" if x is None else f"{100*x:.3f}"


def ci(pair):
    return "—" if pair is None else "["+", ".join(map(pct, pair))+"]"


def render(d):
    results = d["results"]
    vlm = results["vlm"]
    lines = ["# CP21b 并池预评估", "",
             "保留旧池。CP21a 沿用 1/1，CP21b 三视图各自按大框 1.5、小框 0.5 投票。"
             "纯 VLM 在 WBF 和 top-100 之后使用 α=0.20。两路与三路从未加面积权的 VLM 出发，"
             "直接复用 #45 的 CP9 输入与目标六个分位点。VLM/TM/CP18a 权重 1.5/1/0.5，"
             "坐标权与 mask 倍率均为 1，IoU 0.70，CP18a 阈值 0.05、幂 1.4，TM 阈值 0.013。"
             "无 TM 时删除该路。融合后分数乘 (clamp(area, 0.0001, 0.25)/0.25)^0.05。"
             "α=0.06 只作敏感性检查。", "",
             "## 评估边界", "",
             "官方 Fold 0 共 400 图、310 场景。五个外折各用对应的 CP14 历史配方，在其余四个内折汇总 AP 选权重，"
             "保留各内折得分。fixed 固定 α，tuned 在 0.20、0.15、0.25 中选择。"
             "不同外折的 α 会影响拼接后的跨图排名。剪枝独立重选权重。"
             "三视图及 merged 各覆盖 400/400，AP50、AP75、mAP 与原始报告完全相同。", "",
             "lock 用排除 77 图涉及的全部场景后剩余 277 图的历史 OOF 预测选配方。"
             "固定配方在 400 图上的回放包含选型图，泛化判断以外折为准。"
             "blind 每个外折再从这 277 图中排除外折场景、用同一外折底池重新选权重。"
             "历史 CP14、CP21a 和 #45 校准均视为冻结输入。77 图含历史重叠，29 图沿用原 unleaked 清单。"
             "400 图两路中的 CP18a 用 Fold 0 验证缓存，部署时才使用三折全量预测。", "",
             "指标单位为 %，差值为百分点。按场景配对重采样 1,000 次，种子 20，取 2.5 与 97.5 分位数。"
             "每次仅平均有 GT 的类，单类区间排除该类无 GT 的抽样。区间条件于现有预测，未作多重比较校正。"
             "JSON 保留逐类、noTri、noC7 及 mAP 的区间和两两差值。", ""]

    def table(head, rows):
        for row in [head, ["---"]*len(head), *rows]:
            lines.append("| "+" | ".join(map(str, row))+" |")
        lines.append("")

    table(["CP21b", "AP50", "AP75", "mAP"], [[k, *[pct(d["views"][k][f]) for f in
          ("map50", "map75", "map50_95")]] for k in (*VIEWS, "merged")])
    lines.extend(["#44 嵌套值为 53.734 / noTri 54.079，固定值为 53.696 / 54.038。"
                  "两者及 #45 三组基线的逐类与总体指标最大复现误差均为 0。", ""])
    fields = ["map50_95", "map50", "map75", "noTri", "noC7", "small_ap75", "360p", "1080p",
              "light_ap", "sign_ap75", "common9", "gt_weighted"]
    for tag, title in (("vlm", "纯 VLM"), ("400", "400 图自研两路"), ("77", "77 图三路"), ("29", "29 图三路")):
        lines.extend(["## "+title, ""])
        variants = results[tag]
        rows = []
        keys = (["44", "44nested", "fixed", "tuned", "prune_fixed", "prune_tuned", "lock", "merged",
                 *("minus_"+v for v in VIEWS)] if tag == "vlm" else
                ["45", "lock", "a06", "old_nested", "nested", "blind"])
        if tag == "400":
            keys.append("nested_area")
            lines.extend(["nested_area ???????????????? 0.05 ? 0.06?????? "+
                          ", ".join(str(v["alpha"]) for v in d["area_choices"])+"?", ""])
        for k in keys:
            r = variants[k]
            base = ("44" if tag == "vlm" else "45")
            if k in ("fixed", "tuned"):
                base = "44nested"
            if k.startswith("prune_"):
                base = k[6:]
            if k.startswith("minus_") or k == "merged":
                base = "lock"
            if k in ("nested", "nested_area"):
                base = "old_nested"
            diff = r["metrics"]["map50_95"]-variants[base]["metrics"]["map50_95"]
            rows.append([k, *[pct(r["metrics"][f]) for f in fields], ci(r["ci"]["map50_95"]),
                         base, pct(diff), ci(r["paired"][base]["map50_95"]), ci(r["paired"][base]["noC7"])])
        table(["配方", *fields, "mAP 95% CI", "对照", "Δ", "Δ 95% CI", "Δ noC7 CI"], rows)

    lines.extend(["## 纯池消融", "",
                  "剪枝只去掉 legacy_gray、gray_cp11_tiles、wevis4_cp11_tiles。"
                  "重选后 small AP75 从 22.671 降至 18.293，360p 与 sign AP75 也下降。保留全部原子。"
                  "预合并以相同单原子权重入池。下表为完整池减去移除该视图后的池，正值表示保留有益。", ""])
    rows = []
    for v in (*VIEWS, "merged"):
        key = "merged" if v == "merged" else "minus_"+v
        row = [v if v != "merged" else "扁平减预合并"]
        for c in ("map50_95", "11", "8", "1", "7"):
            def value(k):
                m = vlm[k]["metrics"]
                return m[c] if c == "map50_95" else m["per_class"][c]["ap"]
            row.append(pct(value("lock")-value(key))+" "+ci(vlm["lock"]["paired"][key][c]))
        rows.append(row)
    table(["贡献", "mAP", "tricycle", "light", "boat", "ball"], rows)
    lines.extend(["reverse 的 tricycle 增益区间为正，但仅有 7 个 GT。其余三类及总体区间均跨零。"
                  "mirror 是唯一总体边际区间完全为正的视图。", ""])
    table(["大框", "小框", "保留 400", "剪枝 400", "保留 277", "剪枝 277"],
          [[*a["point"], pct(a["full"]), pct(b["full"]), pct(a["clean"]), pct(b["clean"])]
           for a, b in zip(d["selection"]["False"]["grid"], d["selection"]["True"]["grid"], strict=True)])
    lines.extend(["## 校准与稀有类审计", "",
                  "沿用原门禁的 IoU≥0.5 证据匹配和 CP18a 审计阈值 0.04。V/D 中位比至少 4，q99 比至少 1.5，"
                  "D>Vm 至多 5%，Top-K 闯入至多 1.5% 且 tricycle 前十零闯入，共识框 VLM 质量份额至少 45%。"
                  "400 图无 TM。小样本最低 K=15，罕见类不足 15 个时列出全部。"
                  "两版均未通过验证集 Top-K，77/29 图 q99 也未达标。此处不能宣称已通过出包门禁。", ""])
    rows, traces = [], []
    for t in ("400", "77", "29"):
        for key in ("45", "lock", "a06"):
            r = d["audits"][t][key]
            rows.append([t, key, r["vd_ratio"], r["q99_ratio"], pct(r["det_gt_med_vlm"]),
                         pct(r["topk_intruder_rate"]), pct(r["vlm_both_mass_share"]),
                         *[r["rare_intruders"][i] for i in ("11", "7", "1")]])
            if key == "lock":
                for label in ("tricycle", "ball", "boat"):
                    codes = {"vlm": "V", "tm": "T", "cp18a": "D"}
                    traces.append([t, label, " ".join("".join(codes[i] for i in e["source"])
                                 for e in r["leaders"][label])])
    table(["图", "配方", "V/D", "q99", "D>Vm", "闯入", "V 份额", "tri@10", "ball@25", "boat@25"], rows)
    table(["图", "类", "前 15 逐名来源，V 为 VLM，T 为 TM，D 为 CP18a"], traces)
    lines.extend(["## 误差分解与 Wave 4", ""])
    classes = "person boat animal seat sign bicycle car ball light garbage_can uav tricycle".split()
    rows = []
    for i, name in enumerate(classes):
        c = str(i)
        r = vlm["lock"]["metrics"]["per_class"][c]
        rows.append([name, r["gt"], pct(vlm["44"]["metrics"]["per_class"][c]["ap"]),
                     *[pct(r[f]) for f in ("ap", "ap50", "ap75", "recall50", "recall75")]])
    table(["类", "GT", "#44 AP", "锁定 AP", "AP50", "AP75", "R50", "R75"], rows)
    lines.extend(["每个 GT 独立取同类最高 IoU。低于 0.5 计漏检，0.5 至不足 0.75 计定位不足。"
                  "此诊断允许共用候选，漏检含严重偏移及错类。small 为原图面积不超过 1024 像素。", ""])
    table(["组", "漏检", "定位不足", "达 0.75", "漏检占失败", "定位占失败"],
          [[k, a, b, c, pct(a/(a+b)), pct(b/(a+b))] for k, (a, b, c) in d["errors"]["lock"].items()])
    lines.extend(["建议先用约 1.5 小时做 CP17b 跨族门禁。现有自研两路相对纯池提高约 1.63 点，"
                  "值得低成本验证另一检测器是否还能补漏。随后优先 CP21d，保留旧 tile 后小目标仍有 170 个定位不足，"
                  "sign AP75 下降，建议重点看小框与标志定位。最后做 CP21c，现有 2B 与 4B 已并池，"
                  "尚无额外 2B 复刻的独立增益证据。此排序属于实验建议，未运行任何新训练。", "",
                  "## 运行", "", "在 CP20 仓库运行以下两步重建验证记录。", "",
                  "    python cp20_cp21b.py", "    python cp20_cp21b_report.py", "",
                  "全量预测到齐并获准使用后，单独运行以下命令。", "",
                  "    python cp20_cp21b_package.py", "",
                  "输出在 runs/cp21b-prestudy/packages 下的 vlm 与 3way 目录。"
                  "门禁拒绝时返回非零状态，保留审计文件供复核。脚本不上传。", ""])
    (OUT/"report.md").write_bytes("\n".join(lines).encode())


if __name__ == "__main__":
    render(read_json(OUT/"report.json"))
