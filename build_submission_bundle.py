"""Prepare a reviewable AI Studio project version without bundling contest images."""

from __future__ import annotations

import csv
import json
import subprocess
import uuid
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent
BASELINE = ROOT / "baseline"
OUT = ROOT / "submission"
OUT.mkdir(exist_ok=True)


def source_archive() -> None:
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=BASELINE).decode().split("\0")
    keep_roots = {"pyproject.toml", "setup.py", "requirements.txt", "LICENSE", "LICENSE.md"}
    target = OUT / "source.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        archive.write(ROOT / "competition.py", "competition.py")
        archive.write(ROOT / "train_yolo26.py", "train_yolo26.py")
        archive.write(ROOT / "train_faster_rcnn.py", "train_faster_rcnn.py")
        archive.write(ROOT / "ensemble.py", "ensemble.py")
        archive.write(OUT / "README.md", "README.md")
        for name in tracked:
            if name and (name.startswith("ultralytics/") or name in keep_roots):
                path = BASELINE / name
                if path.is_file():
                    archive.write(path, "baseline/" + name)
    print(target, target.stat().st_size)


def notebook() -> None:
    results = ROOT / "work" / "runs" / "rgbdt-s-960-v1" / "results.csv"
    best = None
    if results.exists():
        with results.open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        if rows:
            best = max(rows, key=lambda x: float(x["metrics/mAP50-95(B)"]))
    metric = (
        f"截至生成本版本，本地留出验证集（400 组）的最佳 mAP@50–95 为 "
        f"{float(best['metrics/mAP50-95(B)']):.4f}（第 {best['epoch']} 轮）。"
        if best else "训练仍在进行，待填写留出验证集分数。"
    )

    def md(value: str) -> dict:
        return {"cell_type": "markdown", "id": uuid.uuid4().hex[:8], "metadata": {}, "source": value.splitlines(keepends=True)}

    def code(value: str) -> dict:
        return {"cell_type": "code", "id": uuid.uuid4().hex[:8], "execution_count": None, "metadata": {}, "outputs": [], "source": value.splitlines(keepends=True)}

    cells = [
        md(
            "# 多模态目标检测：RGB、红外与深度融合\n"
            "本项目用于 2026 模式识别跨校课程竞赛。模型从赛事提供的 Train2000 学习，"
            "仅用 Test1000 做推理。`source.zip` 包含完整训练与推理代码；`results.zip` 在比赛提交窗口单独上传。\n"
        ),
        code("print('RGBDT competition project is ready')\n"),
        md(
            "## 方法\n"
            "- 对原始标注进行数值合法性检查、越界裁剪和重复框去除。\n"
            "- 将 16 位深度图按 0–20 米范围映射到 8 位，远距无效像素置零。\n"
            "- YOLO11s 主干使用 COCO 公开预训练权重初始化。RGB、红外和深度分支各自编码；"
            "通道与空间门控融合，训练时随机屏蔽辅助模态来缓解模态噪声。\n"
            "- 从 2000 组中固定划分 1600 组训练、400 组验证，确保 12 类均出现在验证集；"
            "对稀有类所在图像重复采样。所有模型选择只依据训练集划出的验证集。\n"
            f"{metric}\n"
        ),
        md(
            "## 文件与复现\n"
            "官方数据按 `data/Train2000/{visible,infrared,depth,labels}` 和 "
            "`data/Test1000/{visible,infrared,depth}` 放置。`source.zip` 解压到项目根目录，"
            "使用 Python 3.10、PyTorch 2.6 和 CUDA 环境。代码来自赛事提供的 "
            "[MMD_baseline](https://github.com/Hongyao-Chen/MMD_baseline) "
            "提交 `120b08d8f223faafbcfe1e3c078d6097512bf6de`，并包含本项目的修改。"
            "赛事图像与原始标注不包含在版本文件中。\n"
        ),
        code("# 在具备 GPU 与官方数据的环境执行\n!unzip -o source.zip\n!python competition.py train --name rgbdt-s-960-v1 --scale s --epochs 80 --imgsz 960 --batch 6 --cache ram\n"),
        code("# 训练完成后根据最佳检查点生成赛题要求的 1000 个 TXT 文件\n!python competition.py predict --name rgbdt-s-960-v1 --imgsz 960 --batch 1\n!python competition.py check-zip\n"),
        md(
            "## 输出格式\n"
            "每张测试图对应一个同名 TXT 文件。每行六列：类别、归一化中心 x/y、"
            "归一化宽/高、置信度。每张图最多 100 个框，空结果保留空文件。"
            "`competition.py check-zip` 会检查归档数量、文件名和取值范围。\n"
        ),
    ]
    data = {
        "cells": cells,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3.10"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    target = OUT / "main.ipynb"
    target.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(target, target.stat().st_size)


if __name__ == "__main__":
    source_archive()
    notebook()
