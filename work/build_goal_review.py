"""Build the Notebook and code snapshot that correspond to a goal-run ZIP."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from auto_pipeline import BASE_MEMBERS
from competition import verify_archive
from goal_candidate import BASELINE_MODE, MODES, SLOT_MODES


def digest(path):
    sha256 = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(block)
    return sha256.hexdigest()


def cell(kind, cell_id, content):
    value = {"cell_type": kind, "id": cell_id, "metadata": {}, "source": content.splitlines(keepends=True)}
    if kind == "code":
        value.update(execution_count=None, outputs=[])
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=("yolo", "edgecrafter", "rtdetr", "deimv2-dual"), default="yolo")
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--model-config", type=Path, help="The flattened EdgeCrafter run configuration")
    parser.add_argument("--edge-reference", type=Path)
    parser.add_argument("--edge-reference-mode", choices=("swap", "large-swap"), default="swap")
    parser.add_argument("--native-reference", choices=("edgecrafter", "deimv2"), default="edgecrafter")
    parser.add_argument("--zip", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--imgsz", type=int)
    parser.add_argument("--replace", choices=[tag for tag, *_ in BASE_MEMBERS])
    parser.add_argument("--mode", choices=tuple(dict.fromkeys((*MODES, *SLOT_MODES, BASELINE_MODE))), required=True)
    parser.add_argument("--reference-11m", type=Path)
    parser.add_argument("--yolo26m-replacement", type=Path)
    parser.add_argument("--yolo26m-mode", choices=("swap", "large-swap"), default="swap")
    parser.add_argument("--val", type=float, required=True)
    parser.add_argument("--val-size", type=int, default=400)
    parser.add_argument("--method", required=True)
    args = parser.parse_args()
    if args.mode != BASELINE_MODE and (args.candidate is None or not args.imgsz or not args.replace):
        parser.error("candidate modes require --candidate, --imgsz, and --replace")
    if args.family == "yolo" and args.mode not in (*MODES, BASELINE_MODE):
        parser.error("This fusion mode requires an EdgeCrafter or RT-DETR candidate")
    if args.family != "yolo" and (not args.reference_11m or args.mode not in SLOT_MODES
                                  or args.replace not in ("fr768", "p2_960")):
        parser.error("New model families require the 11m reference and a supported slot replacement")
    if args.edge_reference and args.family != "rtdetr":
        parser.error("The EdgeCrafter reference requires RT-DETR")
    if args.yolo26m_replacement and args.family not in ("rtdetr", "deimv2-dual"):
        parser.error("The 26m replacement uses the RT-DETR ensemble entry point")
    if args.yolo26m_mode != "swap" and not args.yolo26m_replacement:
        parser.error("--yolo26m-mode requires --yolo26m-replacement")
    if args.edge_reference and args.replace == "p2_960" and (
        args.edge_reference_mode != "large-swap" or args.mode != "small-swap"
    ):
        parser.error("For the P2 slot, preserve EdgeCrafter medium/large boxes and replace only the small boxes")
    dual_deim = args.family == "deimv2-dual"
    if dual_deim and (args.replace, args.mode, args.yolo26m_mode) != ("fr768", "small-swap", "swap"):
        parser.error("Dual DEIMv2 requires fr768 small-swap and the fixed 26l replacement")
    if dual_deim and not args.yolo26m_replacement:
        parser.error("Dual DEIMv2 requires --yolo26m-replacement")
    use_deim = dual_deim or args.native_reference == "deimv2"
    if use_deim and not (dual_deim or args.edge_reference):
        parser.error("DEIMv2 is used as the native reference for an RT-DETR combination")
    needs_native = dual_deim or args.family == "edgecrafter" or args.edge_reference is not None
    if needs_native and not args.model_config:
        parser.error("The native ViT detector requires --model-config")

    verify_archive(args.zip)
    candidate = args.candidate.resolve(strict=True).relative_to(ROOT).as_posix() if args.candidate else None
    reference_11m = args.reference_11m.resolve(strict=True).relative_to(ROOT).as_posix() if args.reference_11m else None
    edge_reference = args.edge_reference.resolve(strict=True).relative_to(ROOT).as_posix() if args.edge_reference else None
    replacement_26m = (args.yolo26m_replacement.resolve(strict=True).relative_to(ROOT).as_posix()
                       if args.yolo26m_replacement else None)
    args.output.mkdir(parents=True, exist_ok=False)
    source = args.output / f"{args.output.name}-source.zip"
    tracked = subprocess.check_output(["git", "-C", str(ROOT / "baseline"), "ls-files", "-z"]).decode().split("\0")
    paths = [
        "competition.py", "ensemble.py", "train_faster_rcnn.py", "train_yolo26.py", "train_local.py",
        "work/goal_candidate.py", "work/prepare_small_crops.py", "work/prepare_expanded_split.py",
        "work/init_yolo26_p2.py", "work/auto_pipeline.py",
    ]
    paths.extend("baseline/" + path for path in tracked if path.startswith("ultralytics/") or path in {"LICENSE", "pyproject.toml"})
    paths_for_family = {
        "edgecrafter": ["work/evaluate_edgecrafter_trial.py", "work/prepare_edgecrafter_trial.py",
                       "work/external/EdgeCrafter/LICENSE.md", "work/prepare_detection_coco.py"],
        "deimv2": ["work/evaluate_edgecrafter_trial.py", "work/prepare_deimv2_trial.py",
                   "work/run_deimv2_training.py", "work/prepare_edgecrafter_trial.py",
                   "work/external/DEIMv2/LICENSE.md", "work/prepare_detection_coco.py"],
        "rtdetr": ["work/rtdetr_trial.py", "work/midfusion.py", "work/prepare_detection_coco.py",
                   "work/external/rtdetr-v2-r18/config.json", "work/external/rtdetr-v2-r18/preprocessor_config.json"],
    }
    paths.extend(paths_for_family.get(args.family, []))
    if dual_deim:
        paths.extend([*paths_for_family["deimv2"], "work/evaluate_deim_dual.py"])
    if args.edge_reference:
        paths.extend(path for path in paths_for_family[args.native_reference] if path not in paths)
    native_config = "work/deimv2-submission.yml" if use_deim else "work/edgecrafter-submission.yml"
    checkpoints = dict.fromkeys(w.relative_to(ROOT).as_posix() for _, w, *_ in BASE_MEMBERS)
    checkpoints.update(dict.fromkeys(path for path in (candidate, reference_11m, edge_reference, replacement_26m)
                                     if path is not None))
    with ZipFile(source, "w", ZIP_DEFLATED) as archive:
        for name in paths:
            archive.write(ROOT / name, name)
        archive.writestr("checkpoints.sha256", "".join(f"{digest(ROOT / name)}  {name}\n" for name in checkpoints))
        if args.candidate is not None:
            training = args.candidate.parent.parent / "results.csv"
            if training.is_file():
                archive.write(training, "candidate-training.csv")
        if needs_native:
            import yaml

            config = yaml.safe_load(args.model_config.read_text(encoding="utf-8"))
            config["output_dir"] = f"work/reproduced/{'deimv2' if use_deim else 'edgecrafter'}-run"
            for split in ("train", "val"):
                dataset = config[f"{split}_dataloader"]["dataset"]
                dataset["img_folder"] = "data/Train2000/visible"
                dataset["ann_file"] = f"work/splits-coco-goal/{split}.json"
            archive.writestr(native_config, yaml.safe_dump(config, sort_keys=False))
    with ZipFile(source) as archive:
        if archive.testzip() is not None:
            raise ValueError("Invalid source archive")

    heading = f"""# 多模态目标检测
{args.method}

固定验证集 {args.val_size} 组，本地统一评估 mAP50–95 为 **{args.val:.5f}**。训练与选型使用 Train2000 的固定划分，Test1000 用于最终离线推理。结果包 SHA256 为 `{digest(args.zip)}`。

源码包包含推理、训练入口和权重清单。将 `checkpoints.sha256` 列出的权重和比赛数据放在对应路径，使用 PyTorch、TorchVision 和 CUDA 执行下方单元。源码包未附训练和测试图像或模型权重。
"""
    if use_deim:
        heading += """
将 [DEIMv2 官方代码](https://github.com/Intellindust-AI-Lab/DEIMv2) 放在 `work/external/DEIMv2`，安装其运行依赖，包括 faster-coco-eval。源码包包含其许可文本、本次推理配置和 TorchVision 兼容训练入口。
"""
    elif needs_native:
        heading += """
将 [EdgeCrafter 官方代码](https://github.com/Intellindust-AI-Lab/EdgeCrafter) 放在 `work/external/EdgeCrafter`，并按上游要求配置依赖。源码包包含其许可文本及本次微调和推理配置。
"""
    if dual_deim:
        inference = [
            "work/evaluate_deim_dual.py", "--checkpoint", candidate, "--config", native_config,
            "--yolo26m-replacement", replacement_26m,
        ]
    elif args.family == "edgecrafter":
        inference = [
            "work/evaluate_edgecrafter_trial.py", "--upstream", "work/external/EdgeCrafter",
            "--config", native_config, "--checkpoint", candidate,
        ]
    elif args.family == "rtdetr":
        heading += """
RT-DETRv2 推理使用 Transformers 4.57.6，处理器与模型结构配置随源码附带。
"""
        inference = ["work/rtdetr_trial.py", "evaluate", "--checkpoint", candidate, "--imgsz", str(args.imgsz)]
        if replacement_26m:
            inference.extend(["--yolo26m-replacement", replacement_26m, "--yolo26m-mode", args.yolo26m_mode])
        if edge_reference:
            inference.extend(["--edge-reference", edge_reference, "--edge-reference-mode", args.edge_reference_mode,
                              "--edge-config", native_config])
            if use_deim:
                inference.extend(["--edge-upstream", "work/external/DEIMv2"])
    else:
        inference = ["work/goal_candidate.py"]
    if args.family == "yolo" and candidate is not None:
        inference.extend(["--candidate", candidate, "--imgsz", str(args.imgsz)])
    if args.replace and not dual_deim:
        inference.extend(["--replace", args.replace])
    if not dual_deim:
        inference.extend(["--mode", args.mode])
    inference.extend(["--device", "0" if args.family == "yolo" else "cuda:0",
                      "--output", "work/reproduced/results.zip"])
    if reference_11m is not None:
        inference.extend(["--reference-11m", reference_11m])
    code = f"""from subprocess import run
from sys import executable
from zipfile import ZipFile

with ZipFile({source.name!r}) as source:
    source.extractall()
run([executable, *{inference!r}], check=True)
"""
    compile(code, "main.ipynb", "exec")
    notebook = {
        "cells": [cell("markdown", "candidate-description", heading), cell("code", "candidate-inference", code)],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    (args.output / "main.ipynb").write_text(json.dumps(notebook, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Review files in {args.output.resolve()}")


if __name__ == "__main__":
    main()
