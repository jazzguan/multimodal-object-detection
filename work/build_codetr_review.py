"""Build the reproducibility notebook for the validated Co-DETR supplement."""

import argparse
import json
from pathlib import Path
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile

from build_goal_review import ROOT, cell, digest, verify_archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--agreement-validation", type=Path)
    parser.add_argument("--locked-agreement-validation", type=Path)
    parser.add_argument("--deim-replacement", type=Path)
    parser.add_argument("--salience-pretrained", type=Path)
    parser.add_argument("--salience-checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    supplemental_paths = (args.locked_agreement_validation, args.deim_replacement,
                          args.salience_pretrained, args.salience_checkpoint)
    if any(supplemental_paths) and (not all(supplemental_paths) or not args.agreement_validation):
        parser.error("Salience supplementation requires all four replacement inputs and the agreement control")
    report = json.loads(args.validation.read_text(encoding="utf-8"))
    selected = report["selected_mode"]
    if not selected or not report["fixed_modes"][selected]["passed"]:
        parser.error("The Co-DETR validation gate has not passed")
    row = report["fixed_modes"][selected]
    if args.agreement_validation:
        agreement = json.loads(args.agreement_validation.read_text(encoding="utf-8"))
        if not agreement["passed"] or abs(agreement["reference"]["val"] - row["val"]) > 1e-9:
            parser.error("The agreement report must qualify against the exact supplementary model")
        row = agreement["candidate"]
    if args.locked_agreement_validation:
        replacement = json.loads(args.locked_agreement_validation.read_text(encoding="utf-8"))
        if not replacement["passed"] or replacement["baseline"] != row:
            parser.error("The replacement must pass against the exact agreement control")
        row = replacement["candidate"]
    verify_archive(args.zip)
    candidate = Path(report["checkpoint"]).resolve().relative_to(ROOT).as_posix()
    deim_checkpoint = "work/deimv2-l-896-e8-goal-v2/run/checkpoint0007.pth"
    if args.deim_replacement:
        deim_checkpoint, salience_pretrained, salience_checkpoint = (
            path.resolve(strict=True).relative_to(ROOT).as_posix() for path in supplemental_paths[1:]
        )
    config = "work/codetr-swint3x-896-e8-v1/config.py"
    base_source = ROOT / "work/review/DEIM896E8-DUAL-52806/DEIM896E8-DUAL-52806-source.zip"
    args.output.mkdir(parents=True, exist_ok=False)
    source = args.output / f"{args.output.name}-source.zip"
    co_repo = ROOT / "work/external/Co-DETR"
    tracked = subprocess.check_output(["git", "-C", str(co_repo), "ls-files", "-z"]).decode().split("\0")
    with ZipFile(base_source) as base, ZipFile(source, "w", ZIP_DEFLATED) as bundle:
        for name in base.namelist():
            if name != "checkpoints.sha256":
                bundle.writestr(name, base.read(name))
        extra_checkpoints = [candidate]
        if args.deim_replacement:
            extra_checkpoints.extend((deim_checkpoint, salience_pretrained, salience_checkpoint))
        checkpoint_lines = "".join(f"{digest(ROOT / name)}  {name}\n" for name in extra_checkpoints)
        bundle.writestr("checkpoints.sha256", base.read("checkpoints.sha256").decode() + checkpoint_lines)
        for path in [config, "work/prepare_codetr_test.py", "work/export_codetr_predictions.py",
                     "work/evaluate_codetr_candidate.py", "work/evaluate_infrared_increment.py",
                     "work/package_codetr_supplement.py"]:
            bundle.write(ROOT / path, path)
        bundle.write(args.validation, "work/codetr-validation.json")
        if args.agreement_validation:
            bundle.write(args.agreement_validation, "work/codetr-agreement-validation.json")
        if args.locked_agreement_validation:
            bundle.write(args.locked_agreement_validation, "work/codetr-locked-agreement-validation.json")
            for name in ("work/train_salience_convnext.py", "work/export_salience_predictions.py",
                         "work/preflight_salience_convnext.py"):
                bundle.write(ROOT / name, name)
            salience_repo = ROOT / "work/external/Salience-DETR"
            files = subprocess.check_output(["git", "-C", str(salience_repo), "ls-files", "-z"]).decode().split("\0")
            for name in files:
                if name.startswith(("models/", "configs/", "util/")) or name in ("LICENSE", "requirements.txt"):
                    bundle.write(salience_repo / name, f"work/external/Salience-DETR/{name}")
        for name in tracked:
            if name.startswith(("projects/", "mmdet/")) or name in ("tools/test.py", "LICENSE"):
                bundle.write(co_repo / name, f"work/external/Co-DETR/{name}")
    with ZipFile(source) as bundle:
        if bundle.testzip() is not None:
            raise ValueError("Invalid source archive")
    agreement_description = ("额外增补 Co-DETR 两阶段 ROI 的独立候选。对同类 IoU 达到 0.75 且同时获得 DEIMv2 与 Co-DETR 支持的框提高置信度。"
                             if args.agreement_validation else "")
    if args.locked_agreement_validation:
        agreement_description += (" DEIMv2 双位改用小人框相对误差微调首轮检查点。"
                                  "Salience-DETR + ConvNeXt-L 的首轮权重仅补充独立小框。"
                                  " 运行前在 `SALIENCE_PYTHON` 指定装有 PyTorch 2.6、TorchVision、fvcore、"
                                  "iopath 和 yacs 的 Python。源码包含 Salience-DETR `6262e05` 推理实现，"
                                  "评测包通过其 PyTorch 注意力实现生成。")
    heading = f"""# 多模态目标检测 · {args.output.name}
保留 DEIMv2-L 896 双位与 RGB/红外/深度集成，加用 Co-DETR + Swin-T 896 第八轮的中大框。保留原组合中可能在 IoU 0.75 匹配小目标的预测框，再用剩余名额纳入 Co-DETR 的独立小框。
{agreement_description}

固定 400 图 mAP **{row['val']:.5f}**，A/B **{row['A']:.5f} / {row['B']:.5f}**，高 IoU 小框 **{row['small75']}/1318**。Test1000 仅用于最终推理。提交包 SHA256 `{digest(args.zip)}`。

将比赛数据和 `checkpoints.sha256` 中的权重放到对应路径。当前内核运行 DEIMv2 和 PyTorch 2.6 环境，在 `CODETR_PYTHON` 中配置具备 CUDA、PyTorch 2.1.2 和 MMCV-full 1.7.2 的 Python 3.10 路径。源码包包含 Co-DETR 推理代码。将 DEIMv2 官方仓库放到 `work/external/DEIMv2`，并按上游配置依赖。源码包不包含比赛图片或权重。
"""
    roi_code = f'''roi_raw = str(out / "roi.test.pkl")
roi_export = str(out / "roi.test.json")
run([co_python, str(co_root / "tools/test.py"), cfg, {candidate!r}, "--cfg-options",
     "model.eval_module=two-stage", "--out", roi_raw], env=co_env, check=True)
run([co_python, "work/export_codetr_predictions.py", cfg, roi_raw, roi_export], env=co_env, check=True)
agreement_args = ["--roi-predictions", roi_export, "--agreement-validation", "work/codetr-agreement-validation.json"]
''' if args.agreement_validation else "agreement_args = []\n"
    if args.locked_agreement_validation:
        roi_code += f'''small_export = str(out / "salience.test.json")
run([environ.get("SALIENCE_PYTHON", executable), "work/export_salience_predictions.py",
     "--pretrained", {salience_pretrained!r}, "--checkpoint", {salience_checkpoint!r},
     "--split", "test", "--output", small_export], check=True)
agreement_args += ["--locked-agreement-validation", "work/codetr-locked-agreement-validation.json",
                   "--small-supplement-predictions", small_export]
'''
    code = f'''from pathlib import Path
from os import environ, pathsep
from subprocess import run
from sys import executable
from zipfile import ZipFile

with ZipFile({source.name!r}) as archive:
    archive.extractall()
out = Path("work/reproduced/codetr-supplement")
out.mkdir(parents=True, exist_ok=False)
co_python = environ["CODETR_PYTHON"]
co_root = Path("work/external/Co-DETR").resolve()
co_env = dict(environ, PYTHONPATH=str(co_root) + pathsep + environ.get("PYTHONPATH", ""))
run([co_python, "work/prepare_codetr_test.py", "--config", {config!r}, "--output", str(out / "input")], env=co_env, check=True)
cfg = str(out / "input/test_config.py")
raw = str(out / "codetr.test.pkl")
export = str(out / "codetr.test.json")
run([co_python, str(co_root / "tools/test.py"), cfg, {candidate!r}, "--out", raw], env=co_env, check=True)
run([co_python, "work/export_codetr_predictions.py", cfg, raw, export], env=co_env, check=True)
{roi_code}run([executable, "work/package_codetr_supplement.py", "--codetr-predictions", export,
     "--validation", "work/codetr-validation.json", "--deim-config", "work/deimv2-submission.yml",
     "--deim-checkpoint", {deim_checkpoint!r},
     "--output", str(out / "results.zip"), *agreement_args], check=True)
'''
    compile(code, "main.ipynb", "exec")
    notebook = dict(cells=[cell("markdown", "candidate-description", heading), cell("code", "candidate-inference", code)],
                    metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
                    nbformat=4, nbformat_minor=5)
    (args.output / "main.ipynb").write_text(json.dumps(notebook, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
