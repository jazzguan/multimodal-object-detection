"""Combine the fixed validation grids, six gates, serialization and source audits."""
from zipfile import ZipFile

from cp20_relstd_cross import RARE
from cp20_vlmleg_audit import A, OUT, key, leaders, overlap, parse, read_json, save

FIELDS = ["map50_95","map50","map75","small_ap75","light_ap","360p","1080p","common9","gt_weighted","sign_ap75","noTri","noC7"]
PRIMARY = ["A-39-0.12-0.02","B-39-0.15-0.25"]


def pct(x):
    return "—" if x is None else f"{100*x:.3f}"


def ci(v):
    return "["+", ".join(map(pct,v))+"]"


def table(lines,header,rows):
    lines.extend(["", "| "+" | ".join(header)+" |","|"+"---|"*len(header)])
    for row in rows:
        lines.append("| "+" | ".join(map(str,row))+" |")
    lines.append("")


def main():
    lines=["# VLM 单腿面积缩放离线评测","",
           "固定配方只调整 CP9 校准后的 VLM 分数，坐标、TM 和 CP18a 输入保持原值。所有 AP 以百分数表示，配对 CI 为百分点。"
           "每个区间使用相同的 1,000 次整场景有放回抽样。400 图的 #40、#41 均为去 TM 的两路对照，"
           "#41 使用融合后 area^0.05。77/29 为三路，标有 2way 的补充看板全程无 TM。",
           "", "历史固定点复用已落盘的 CP9 输出。strict 固定点逐折重新校准，排除外折及 77 图涉及的全部场景。"
           "嵌套选择在 310 个场景的五个外折上评估，每次内折校准时同时排除外折、内折及 77 图场景，按四个内折的平均 AP 选点。"
           "Test1000 使用历史预计算校准产物，仅用于无标签门禁。"]
    notes=OUT/"inspection.md"
    if notes.exists():
        lines.extend(["",notes.read_text(encoding="utf-8-sig")])
    tests=(OUT/"tests.log").read_text(encoding="utf8")
    tests_ok=tests.rstrip().endswith("OK")
    a400=read_json(OUT/"400-39.json")
    a77=read_json(OUT/"77-39.json")
    a29=read_json(OUT/"29-39.json")
    grid_gates={}
    for p in A:
        k=key(p)
        s=a400["fixed"][k]
        m=s["metrics"]
        n=a29["fixed"][k]["metrics"]
        q=a77["fixed"][k]["metrics"]
        grid_gates[k]=dict(map400=m["map50_95"]>=.558,ci400=s["ci"]["40"][0]>0,
            small75=m["small_ap75"]>=.232,map29=n["map50_95"]>=.627,light29=n["light_ap"]>=.455,
            noC7=q["noC7"]-a77["references"]["40"]["noC7"]>=.006,light77=q["light_ap"]>=.583)
    save(OUT/"fixed-validation-gates.json",grid_gates)
    clipping=read_json(OUT/"clipping.json")
    lines+=["","## 门禁和逐框来源"]
    b0=OUT/"B-39-0.00-0.25/results.zip"
    with ZipFile(b0) as z:
        b_control=parse(z)
    for path in sorted(OUT.glob("*/audit.json")):
        d=read_json(path)
        track=d["track"]
        k=key(d["point"])
        h=d["hard"]
        historical=h["gates_pass"]
        if track=="A":
            valid=all(grid_gates[k].values())
        else:
            mod=read_json(OUT/("400-"+d["source"]+".json"))["nested"]["B"]
            m=mod["metrics"]
            valid=all([m["map50_95"]>=.56015,m["light_ap"]>=.539,m["small_ap75"]>=.23,
                       m["360p"]>=.565,mod["ci"]["40"][0]>0])
            for label,rows in d["rare"].items():
                cls=next(c for c,v in RARE.items() if v==label)
                ctrl=leaders(b_control,cls)
                for r in rows:
                    matches=[(overlap([cls,*r["xywh"]],b),i) for i,(n,_,b) in enumerate(ctrl,1)
                             if n==r["stem"]]
                    ov,i=max(matches,default=(0,0))
                    r["alpha0_rank"]=i if ov>=.7 else None
        rare_ok=not any(r["protected"] and (r["vlm_only_entry"] or r["unsupported_single"])
                                         for rows in d["rare"].values() for r in rows)
        d["six_gates"]=dict(G1_zip=d["bytes"]<=.8*2**20 and historical["g1_audit_size"],
            G2_scores=historical["g2_rank_ratio"] and d["clipping"]["rate"]<.005,
            G3_rare=historical["g3_topk_rare"] and rare_ok,G4_mass=historical["g4_vlm_mass"],
            G5_validation=valid,G6_tests_identity=tests_ok)
        d["fold0_clipping"]=clipping["fold0-"+d["source"]][k]
        save(path,d)
        lines+=["",f"### {path.parent.name}","",
                f"{d['bytes']} bytes，SHA-256 `{d['sha256']}`。六门禁状态 "+
                "，".join(f"{g} {'通过' if ok else '失败'}" for g,ok in d["six_gates"].items())+"。",
                f"mean_boxes {h['mean_boxes']}，q50 {h['q50']}，q90 {d['quantiles']['q90']:.6f}，"
                f"q99_ratio {h['q99_ratio']}，V/D 中位数比 {h['vd_ratio']}，"
                f"检测器单源超过 VLM 单源中位数 {pct(h['det_gt_med_vlm'])}%（上限 5%），"
                f"Top-K 异常源 {h['topk_intruders']}/{h['topk_total']}（上限 1.5%），"
                f"双源重合框 VLM 质量占比 {pct(h['vlm_both_mass_share'])}%，全局 VLM 质量占比 {pct(d['vlm_mass_fraction'])}%。"]
        for label,clip in (("Test1000",d["clipping"]),("Fold0",d["fold0_clipping"])):
            lines+=[f"{label} 触顶 {clip['clipped']}/{clip['total']}（{pct(clip['rate'])}%），"
                    f"未截断分数最高 1% 内 {clip['head_clipped']}/{clip['head_count']}（{pct(clip['head_rate'])}%）。"]
        if path.parent.name in PRIMARY:
            lines+=["","每行给出新排名、图像、归一化框、输出分、融合成员、历史排名。三轮车单列头尾。"]
            for label,rows in d["rare"].items():
                groups=[(label,rows)] if label!="tricycle" else [("tricycle 1–12",rows[:12]),("tricycle 13–15",rows[12:])]
                for name,group in groups:
                    lines+=["",f"#### {name}"]
                    table(lines,["排名","图像","xywh","分数","来源","历史排名","同腿 α=0 排名"],
                          ([r["rank"],r["stem"],", ".join(f"{x:.6f}" for x in r["xywh"]),
                            r["score"],"+".join(r["source"]),r["previous_rank"] or "新入",
                            r.get("alpha0_rank",r["previous_rank"]) or "新入"] for r in group))
    lines+=["","## 400 图嵌套 OOF"]
    for source in ("39","36"):
        d=read_json(OUT/f"400-{source}.json")
        for t,v in d["nested"].items():
            lines+=["",f"源 #{source}，轨道 {t}，各外折选点 "+", ".join(d["choices"][t])+"。"]
            table(lines,FIELDS,[[pct(v["metrics"][f]) for f in FIELDS]])
            lines+=["配对区间 "+", ".join("#"+k+" "+ci(x) for k,x in v["ci"].items())+"。"]
    for path in sorted(OUT.glob("*-*.json")):
        if path.name.split("-")[0] not in ("400","77","29"):
            continue
        d=read_json(path)
        lines+=["",f"## {path.stem} 固定点"]
        rows=[]
        for k,v in d["fixed"].items():
            rows.append([k,*[pct(v["metrics"][f]) for f in FIELDS],
                         *[ci(v["ci"][b]) if b in v["ci"] else "—" for b in ("40","41","36")]])
        table(lines,["α-ref",*FIELDS,"CI vs 40","CI vs 41","CI vs 36"],rows)
        if path.name.startswith("77-"):
            for metric in ("ap","delta"):
                rows=[]
                for k,v in d["fixed"].items():
                    ap=[c["ap"] if c else None for c in (v["metrics"]["per_class"][str(i)] for i in range(12))]
                    if metric=="delta":
                        ap=[x-d["references"]["40"]["per_class"][str(i)]["ap"] if x is not None else None for i,x in enumerate(ap)]
                    rows.append([k,*map(pct,ap)])
                table(lines,[metric,*map(str,range(12))],rows)
    (OUT/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
