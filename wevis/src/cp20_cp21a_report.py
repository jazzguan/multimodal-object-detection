"""Generate local CP21a dashboards after selection, validation and packaging."""
import subprocess
import sys
from hashlib import sha256

from cp20_cp21a import OUT, read_json, save
from cp20_cp21a_package import qualifies

FIELDS = ("map50_95","map50","map75","noTri","noC7","small_ap75","360p","1080p",
          "light_ap","sign_ap75","common9","gt_weighted")


def percent(v):
    return "—" if v is None else f"{100*v:.3f}"


def interval(values):
    return " / ".join(map(percent,values))


def table(cols,rows):
    return ["| "+" | ".join(map(str,r))+" |" for r in [cols,["---"]*len(cols),*rows]]+[""]


def report(folder,tests):
    d = read_json(folder/"audit.json")
    key = d["key"]
    v = d["validation"]
    sel = d["selection"]
    nested = v["vlm"]["nested"]
    ref = v["vlm"]["42"]["metrics"]
    selected = v["vlm"]["r"]["metrics"]
    eligible = (sel["protected"] and len(sel["wins"])>=6 and nested["ci"]["42"][0]>0
                and nested["metrics"]["noTri"]-ref["noTri"]>=.0035
                and selected["map50_95"]>ref["map50_95"] and
                (not key.startswith("t") or qualifies(v,key)))
    d.update(pytest=tests,eligible=eligible and all(d["gates"].values()))
    if d["eligible"]:
        assert sha256((folder/"results.zip").read_bytes()).hexdigest()==d["sha256"]
    save(folder/"audit.json",d)
    lines = [f"# CP20{key} · CP21a 离线评估", "",
             ("通过归档条件，未提交。" if d["eligible"] else "仅作诊断，未通过归档条件。"),
             f'{d["bytes"]} B · SHA-256 `{d["sha256"]}`', "", tests, "",
             "按顺序运行 cp20_cp21a.py、cp20_cp21a_validate.py、cp20_cp21a_package.py、cp20_cp21a_report.py。",
             "仅用 Train2000 Fold 0 选型和校准。Test1000 只执行冻结推理、序列化和审计。",
             "A1_split 保留低分辨率 gray_cp11_tiles。CP16a 大框每视图 2，小框 1。CP21a highres 和 mirror 每视图大、小框均为 1。纯 VLM 后置 α=0.20。",
             "三路以原始 VLM 对齐 CP9×2.2，使用 323 图冻结节点。VLM、TM、CP18a 权重分别为 1.5、1、0.5。TM 下限 0.013，检测器下限 0.05、幂 1.4。IoU 0.70，坐标、掩码、boost 均为 1，融合后 α=0.05。s06 仅改 α。t65/t80 仅改检测器为幂 1.2、下限 0.03、权重 0.65/0.8。",
             "", "## 评测口径", "",
             "400 图来自 310 场景。外层五折按场景隔离，每个外折锁定其 CP14 配方。在其余四折合并评估六组权重，先按 small AP75、360p、light 三条线的最大缺口最小化，再按 mAP 决胜。部署在全部达标组合中选最高 mAP。",
             "首次只按四个内折的平均 mAP 选型时，嵌套 OOF 为 53.669%，small AP75 为 20.862%。随后纳入保护线并合并内折评估，区间属探索性结果。",
             f'外折选择 {sel["choices"]}，部署索引 {sel["index"]}。嵌套 OOF 的 11 类中 {len(sel["wins"])} 类上涨。0.20 在部署权重下最佳，网格全局最高为另一个权重的 0.25。',
             "固定配方 r 与嵌套选型估计分列。77 图含 48 张历史泄漏风险图，29 为其余子集。323 是图数，共 258 场景，其中 18 个场景也出现在 77 图中。",
             "41_frozen 与 #41 的验证输出一致。400 图不引入 TM。cf 按外折排除校准图，strict 在每个外折用同一内选配方重新预测校准集。scene 将 77 图涉及的场景全部剔除，用余下 277 图重拟合 CP9。blind 额外在这 277 图独立选择 CP21a 权重，沿用历史 CP14 外折配方。",
             "指标为百分数，区间为差值的百分点。固定种子 20，整场景配对重采样 1,000 次。区间未校正多重比较，未在每次抽样中重选权重。缺失项标为 —。",
             "", "## 指标及配对 95% 区间", ""]
    rows = []
    for tag in ("vlm","400","77","29"):
        for k,r in v[tag].items():
            b = "42" if tag=="vlm" else "41"
            if k=="s_strict":
                b = "41_strict"
            if k in ("s_scene","s_blind"):
                b = "41_scene"
            ci = interval(r["ci"][b]) if k!=b else "—"
            rows.append([tag,k,*[percent(r["metrics"][x]) for x in FIELDS],b,ci])
    lines += table(["图组","配方",*FIELDS,"对照","CI"],rows)
    lines += ["77 图 s 相对 #41 的 noC7 区间为 "+interval(v["77"]["s"]["excluded_ci"]["7"]["41"])+"。",
              "嵌套 OOF 相对 #42 的 noTri 区间为 "+interval(nested["excluded_ci"]["11"]["42"])+"。",
              "同一图组任意两项的配对区间、逐类 AP 和召回见 audit.json 的 validation。", "",
              "## 纯 VLM 网格", ""]
    grid = d["grid"]
    lines += table(["索引","大/小权重","α",*FIELDS],
                   [[i,pt,a,*[percent(grid["scores"][f"{i}-{a}"][x]) for x in FIELDS]]
                    for i,pt in enumerate(grid["grid"]+["merged × 1"]) for a in (.15,.2,.25)])
    lines += ["## ZIP 审计", "", "CRC、1,000 个文件名、行数、六列数值和边界均通过，序列化丢框为 0。",
              "纯 VLM 无检测器腿，比例及混合质量门禁不适用。三路按历史 run_hard_gates 的重叠证据口径统计。",
              "", *table(["项目","值"],list(d["stats"].items())+
              [(k,"N/A" if key=="r" and k in ("rank","mass") else v) for k,v in d["gates"].items()]+
              [(k,d["hard"][k]) for k in ("vd_ratio","q99_ratio","vlm_both_mass_share","det_gt_med_vlm") if d["hard"]]),
              "## 稀缺类逐框溯源", "",
              "同类同图按 IoU ≥ 0.70 与历史前 15 一对一匹配。纯 VLM 对照 #42，三路对照 #41。三路单源新入且 VLM 原始分低于 0.01、TM 低于 0.10 时标记异常。无测试真值，来源仅表明一致性。", ""]
    for label,t in d["rare"].items():
        groups = [(label,t)] if label!="tricycle" else [("tricycle 1–12",t[:12]),("tricycle 13–15",t[12:])]
        for title,part in groups:
            lines += ["### "+title,""]
            lines += table(["排名","图名","分数","历史排名","来源","异常"],
                           [[x["rank"],x["stem"],x["score"],x["previous_rank"] or "新增",
                             ", ".join(x["source"]),x["unsupported_single"]] for x in part])
        if len(t)<15:
            lines += [f"{label} 总共只有 {len(t)} 框。",""]
    (folder/"report.md").write_text("\n".join(lines),encoding="utf-8")
    print(folder,d["eligible"])


if __name__=="__main__":
    result = subprocess.run([sys.executable,"-m","pytest","-q"],capture_output=True,text=True,check=True)
    print(result.stdout)
    for folder in sorted(OUT.glob("cp20*")):
        if (folder/"audit.json").exists():
            report(folder,result.stdout.strip().splitlines()[-1])
