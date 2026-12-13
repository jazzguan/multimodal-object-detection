"""Summarize the complete CPU sweep and rejection evidence."""

from cp20_ranktransfer import GRID, OUT, read_json, read_trace

SPLITS = ("400", "77", "29")


def pct(x):
    return "—" if x is None else f"{100*x:.4f}"


def table(lines, header, rows):
    lines.append("|" + "|".join(header) + "|")
    lines.append("|" + "|".join(["---"] * len(header)) + "|")
    for row in rows:
        assert len(row) == len(header)
        lines.append("|" + "|".join(map(str, row)) + "|")
    lines.append("")


def blind_possible(a, b):
    m, r, t = a["40"], a["41"], b["41"]

    def passed(key):
        p, q = a[key], b[key]
        return p["map50_95"] >= r["map50_95"] or (
            p["map50_95"] > m["map50_95"]
            and p["noC7"] > m["noC7"]
            and q["map50_95"] >= 0.625
            and q["light_ap"] > t["light_ap"]
        )

    return [k for k in GRID if passed(k)]


def main():
    lines = [
        "# CP20 冻结簇实验记录",
        "",
        "数值为百分数，差值与区间为百分点。所有 ZIP 仅供本地诊断。未归档，未上传。",
        "",
        "## 实验设置",
        "",
        "以归档 #40 的 Top 100 为准，三路和两路分别替换 1/2 和 3/4 的 VLM 分数差乘以 λ。"
        "A1post 在 A1 之后对全簇乘面积因子，指数 0.05。A2 只对纯检测器簇沿用 #41 分数。"
        "A 的名称依次表示分支、分位节点数、λ。skipXC 只去掉最后一次跨类抑制。",
        "",
        "400 图按 310 场景分五折，内折以其余三折拟合、四折合并 AP 选参，外折以其余四折拟合。"
        "77 和 29 为重叠的三路诊断集，拟合排除 77 图所在全部场景。"
        "nested 表示五个外折的拼接结果，没有对应的单一三路配方。"
        "配对区间为按场景重采样 1,000 次的 2.5% 和 97.5% 分位。",
        "",
        "原始 #40 的簇和被替换的分数始终使用历史缓存。其旧 Test1000 分位校准仅用于还原原始预测。"
        "本次拟合仅用 Train2000 Fold 0。重拟合组在各训练折内重建 CP9×2.2，冻结组的目标取历史 F 分数。",
        "",
        "B 以 #41 为锚点。B1 的检测器坐标按原置信度质量加权。"
        "B2 只匹配未与 VLM 融合的同类检测器票，IoU 属于 [0.45,0.70)，双向唯一最优，"
        "各轴中心差至多为较小边的 1/4，宽和高的比值均在 [2/3,1.5]。"
        "密集图定义为至少 10 个真值框，取 400 图真值数上四分位。",
        "",
        "## 复现与跨类抑制",
        "",
        "λ=0 已与 C++ 输出逐框相等，#40 与 #41 各 1,000 个 TXT 逐字节相等。"
        "各验证集两条基线均与历史指标逐项相等。命中数仅指最后一次调用，不据此推断每框此前被抑制的次数。",
        "",
    ]
    rows = []
    for split in (*SPLITS, "test"):
        r = read_json(OUT / f"{split}-identity.json")
        delta = "—"
        if split != "test":
            m = read_json(OUT / f"{split}-A.json")
            delta = f'{100*(m["skipXC"]["map50_95"]-m["40"]["map50_95"]):+.7f}'
        retained = sum(
            1
            for groups in read_trace(split).values()
            for g in groups[:100]
            if "cp18" in g["sources"]
            and abs(g["sources"]["cp18"][5] - g["original"]["cp18"][5] ** 1.4) > 1e-12
        )
        rows.append([split, r["kept"], r["xclass_hits"], retained, delta])
    table(lines, ["图集", "保留框", "再次命中", "命中后仍入簇并保留", "去除后 ΔmAP"], rows)
    for dest, title in ((OUT / "refit", "折内重拟合 F"), (OUT, "冻结历史 F")):
        lines += [
            "## " + title,
            "",
            "外折选择为 " + "、".join(read_json(dest / "selection.json")["choices"]) + "。",
            "",
        ]
        pure = read_json(dest / "pure.json")
        rows = [["历史 F", "—", *[f"{v:.6f}" for v in pure["target"]]]]
        for k in ("32", "128"):
            for key in ("full", "oof"):
                rows.append(
                    [k + " " + key, pct(pure[k][key]), *[f"{v:.6f}" for v in pure[k][key + "_q"]]]
                )
        lines += [
            "纯 VLM 的 #42 AP 为 "
            + pct(pure["raw42"])
            + "%。全折同一函数与各折内部的排序都完全一致。不同外折函数拼接会改变跨折排序。",
            "",
        ]
        table(lines, ["纯 VLM", "mAP", "P10", "P25", "P50", "P75", "P90", "P99"], rows)
        data = {s: read_json(dest / f"{s}-A.json") for s in SPLITS}
        assert not blind_possible(data["77"], data["29"])
        lines += ["全部 18 个固定配方均未通过 77/29 联合条件，即使将明显提升放宽到任意正增益。", ""]
        for split, d in data.items():
            lines += ["### " + split + " 图", ""]
            rows = []
            for k in ["40", "41", *GRID, "skipXC", "nested"]:
                if k not in d:
                    continue
                m = d[k]
                ci = " ~ ".join(map(pct, m.get("delta_ci", []))) or "—"
                rows.append(
                    [
                        k,
                        pct(m["map50_95"]),
                        *[pct(m["map50_95"] - d[x]["map50_95"]) for x in ("40", "41")],
                        *[
                            pct(m[x])
                            for x in ("map50", "map75", "small_ap75", "360p", "light_ap", "noC7")
                        ],
                        ci,
                    ]
                )
            table(
                lines,
                [
                    "配方",
                    "mAP",
                    "Δ40",
                    "Δ41",
                    "AP50",
                    "AP75",
                    "小框 AP75",
                    "360p",
                    "light",
                    "noC7",
                    "Δ40 CI95",
                ],
                rows,
            )
    lines += ["## B 坐标消融", ""]
    for split in SPLITS:
        d = read_json(OUT / f"{split}-B.json")
        base = read_json(OUT / f"{split}-A.json")["40"]
        lines += [
            f'### {split} 图，其中密集图 {d["41"]["dense_images"]} 张',
            "",
            "各类依次列出 AP75 / AP85 / AP90。",
            "",
        ]
        rows = []
        for k, m in d.items():
            if split == "400":
                assert (
                    m["map75"] - d["41"]["map75"] < 0.004 or m["map50_95"] - d["41"]["map50_95"] < 0.002
                )
            rows.append(
                [
                    k,
                    m["adjusted"],
                    pct(m["map50_95"]),
                    pct(m["map50_95"] - base["map50_95"]),
                    pct(m["map50_95"] - d["41"]["map50_95"]),
                    pct(m["map50"]),
                    pct(m["map75"]),
                    pct(m["map75"] - d["41"]["map75"]),
                    pct(m["dense50"]),
                    *[
                        (
                            " / ".join(pct(m["per_class"][c][a]) for a in ("ap75", "ap85", "ap90"))
                            if m["per_class"][c]
                            else "—"
                        )
                        for c in ("4", "8", "0", "6")
                    ],
                ]
            )
        table(
            lines,
            [
                "配方",
                "改框",
                "mAP",
                "Δ40",
                "Δ41",
                "AP50",
                "AP75",
                "Δ75 vs 41",
                "密集 AP50",
                "sign",
                "light",
                "person",
                "car",
            ],
            rows,
        )
    lines += [
        "## Test1000 本地审计",
        "",
        "格式、CRC、唯一文件数、置信度及体积检查通过。疑似异常沿用历史判据，即单源且同类 IoU≥0.5 的原始 VLM 分数低于 0.01、TM 低于 0.10。"
        "仅对来源及分数筛查命中的新增疑似框复看原图，未使用测试标签。"
        "与 #40 相比，四包均新增同一 tricycle 单源局部框，图 000002_085_00000001 的簇 9。"
        "该框只覆盖洒水三轮车后部，已出现在 #41 第 15 名。相对 #41 无新增可疑单源。",
        "",
    ]
    rows = []
    for tag in ("refit/A1-32-1.0", "A1-32-0.75", "B1-0.5", "B2-0.25"):
        folder = OUT / tag
        a = read_json(folder / "audit.json")
        lines += [
            "### " + tag,
            "",
            str((folder / "results.zip").resolve()),
            "",
            f'{a["bytes"]} B · SHA-256 `{a["sha256"]}`',
            "",
            "各类新增数均对照 #41。完整逐框来源和坐标见同目录 audit.json。",
            "",
        ]
        rows = []
        for c, v in a["rare"].items():
            rows.append(
                [
                    c,
                    len(v),
                    sum(r["old41"] is None for r in v),
                    sum(r["old41"] is None and len(r["support"]) == 1 for r in v),
                    sum(r["old40"] is None and r["suspect"] for r in v),
                ]
            )
        table(lines, ["类", "检查框数", "新入榜", "新增单源", "相对 #40 新疑似"], rows)
    (OUT / "report.md").write_text("\n".join(lines), encoding="utf8")


if __name__ == "__main__":
    main()
