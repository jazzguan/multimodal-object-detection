"""Collect one completed DGX checkpoint, record its tested source and archive its submission."""
import argparse
import json
from pathlib import Path
import subprocess
import socket
import time
import sys



ROOT=Path(__file__).resolve().parent
EXPERIMENTS={
    2:("三模态增强与输入表示消融","ablation.json",8),
    3:("训练标签审计与微调范围消融","ablation.json",6),
    4:("检测奖励 GRPO 后训练","best.json",3),
    5:("置信度校准与跨架构融合",None,0),
    6:("场景分组五折集成",None,5),
}
SOURCES={
    2:[],
    3:["audit_labels.py","detector_records.py","run_cp3.py","run_cp2.py","train_wevis.py","compare_vlm.py"],
    4:["grpo_wevis.py","detection_reward.py"],
    5:["compare_vlm.py","detector_records.py","label_scores.py","ensemble_wevis.py"],
    6:["compare_vlm.py","main.py","detector_records.py","grpo_wevis.py","run_cp6.py","grouped_folds.py","cp6_ensemble_metrics.py"],
}


def git(*args):
    return subprocess.check_output(["git",*args],cwd=ROOT,text=True,encoding="utf8").strip()


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("number",type=int,choices=range(2,7))
    cli.add_argument("--host",default="dgx6")
    cli.add_argument("--test-visible",type=Path,required=True)
    args=cli.parse_args()
    n=args.number
    cp=f"cp{n}"
    if git("branch","--show-current")!="feat/wevis2-enhance":
        raise ValueError("Expected feat/wevis2-enhance")
    out=ROOT/"runs"/"collected"/cp
    out.mkdir(exist_ok=True,parents=True)
    opts=["-o","BatchMode=yes","-o","StrictHostKeyChecking=yes","-o","ConnectTimeout=10"]
    # Resolve once for this collection. Keep the SSH alias and its pinned
    # host-key identity across all the transfers, even if mDNS drops briefly.
    settings = subprocess.check_output(["ssh","-G",args.host], text=True)
    config = dict(line.split(" ",1) for line in settings.splitlines() if " " in line)
    if config.get("hostkeyalias") and config.get("addressfamily")=="inet6":
        for attempt in range(3):
            try:
                addresses=socket.getaddrinfo(config["hostname"],None,socket.AF_INET6,socket.SOCK_STREAM)
                address=socket.getnameinfo(addresses[0][4],socket.NI_NUMERICHOST)[0]
                opts.extend(["-o",f"HostName={address}"])
                break
            except OSError:
                time.sleep(1)
    def transfer(command):
        for attempt in range(3):
            result = subprocess.run(command)
            if result.returncode == 0:
                return
            if result.returncode != 255 or attempt == 2:
                result.check_returncode()
            time.sleep(2**attempt)
    def get(remote,local):
        transfer(["scp",*opts,f"{args.host}:wevis2-enhance/{remote}",str(local)])
    summary,selection,count=EXPERIMENTS[n]
    exp=f"runs/{cp}"
    source=exp
    extra=[]
    if selection:
        get(f"{exp}/{selection}",out/selection)
        doc=read(out/selection)
        if n in (2,3):
            if len(doc["trials"])!=count:
                raise ValueError("Incomplete ablation")
            reports={}
            for trial in doc["trials"]:
                trial_dir=Path(trial["output"])
                if trial_dir.parts[0]!="runs" or ".." in trial_dir.parts:
                    raise ValueError("Invalid ablation report path")
                report_path=out/(trial_dir.name+"-400.json")
                get(f"{trial_dir.as_posix()}/val-400.json",report_path)
                candidate=read(report_path)
                if candidate["count"]!=400 or candidate["metrics"]!=trial["metrics"]:
                    raise ValueError(f"Inconsistent ablation report for {trial_dir}")
                reports[trial["model"]]=candidate
            bundle=out/"validation-reports.json"
            bundle.write_text(json.dumps(reports,ensure_ascii=False,allow_nan=False),encoding="utf8")
            extra.append(bundle.name)
            best=doc["best"]
        else:
            best=doc
        source=best["output"]
        if not source.startswith("runs/") or any(part==".." for part in Path(source).parts):
            raise ValueError("Invalid selected result path")
        extra.append(selection)
    if n==2:
        transfer(["ssh",*opts,args.host,"cd ~/wevis2-enhance && ~/kaggle/.venv/bin/python cp2_size_metrics.py"])
        get(f"{exp}/size-analysis.json",out/"size-analysis.json")
        extra.append("size-analysis.json")
    if n==3:
        extra.extend(["labels.json","labels.thresholds.json"])
        get(f"{exp}/labels.thresholds.json",out/"labels.thresholds.json")
        get(f"{exp}/labels.json",out/"labels.json")
        if len(read(out/"labels.json"))!=1600:
            raise ValueError("Incomplete training label audit")
        for trial in doc["trials"]:
            log_name=f"{trial['model']}-training.json"
            get(f"{trial['output']}/training/training.json",out/log_name)
            extra.append(log_name)
    if n==4:
        extra.extend(["validation-curve.json","sft-precision.json"])
        get(f"{exp}/sft-precision.json",out/"sft-precision.json")
        for round_index in range(1,4):
            name=f"grpo{round_index}-reward.json"
            get(f"{exp}/grpo{round_index}/reward-curve.json",out/name)
            extra.append(name)
        get(f"{exp}/validation-curve.json",out/"validation-curve.json")
        if len(read(out/"validation-curve.json"))!=count:
            raise ValueError("Incomplete GRPO curve")
    if n==5:
        extra.append("calibration.json")
        get(f"{exp}/calibration.json",out/"calibration.json")
    if n==6:
        transfer(["ssh",*opts,args.host,"cd ~/wevis2-enhance && ~/kaggle/.venv/bin/python cp6_ensemble_metrics.py"])
        get(f"{exp}/ensemble-comparison.json",out/"ensemble-comparison.json")
        extra.append("ensemble-comparison.json")
        extra.extend(["fold-metrics.json","groups.json","throughput.json"])
        get(f"{exp}/throughput.json",out/"throughput.json")
        get(f"{exp}/fold-metrics.json",out/"fold-metrics.json")
        get("runs/cp6-folds/groups.json",out/"groups.json")
        if len(read(out/"fold-metrics.json"))!=5:
            raise ValueError("Incomplete five-fold evaluation")
    for name in ("val-400.json","results.zip"):
        get(f"{source}/{name}",out/name)
    report=read(out/"val-400.json")
    score=100*report["metrics"]["map50_95"]
    if report["count"]!=400 or len(report["metrics"]["per_class"])!=12:
        raise ValueError("Incomplete common validation")
    # Refuse to include unrelated staged edits. CP2's source is staged from the
    # version actually running while later stages are developed in the worktree.
    staged=set(git("diff","--cached","--name-only").splitlines())
    allowed=set(SOURCES[n])|{"PLAN.md","WEVIS.md",f"{cp}-val.json","collect_checkpoint.py"}
    if n==2:
        allowed.update(["vision_pilot.py","compare_vlm.py","train_wevis.py","run_cp2.py","augment_wevis.py","cp2_size_metrics.py","submission_zip.py","sensor_colormaps.npy"])
    if staged-allowed:
        raise ValueError(f"Unexpected staged files: {staged-allowed}")
    snapshots=out/"source"
    snapshots.mkdir(exist_ok=True)
    for name in SOURCES[n]:
        stage=3 if n==4 else n
        directory="" if name=="grouped_folds.py" else f"runs/cp{stage}-src/"
        temp=snapshots/name
        get(directory+name,temp)
        blob=subprocess.check_output(["git","hash-object","-w","--stdin"],cwd=ROOT,
                                      input=temp.read_text(encoding="utf-8-sig").encode()).decode().strip()
        git("update-index","--add","--cacheinfo","100644",blob,name)
    report_path=ROOT/f"{cp}-val.json"
    report_path.write_bytes((out/"val-400.json").read_bytes())
    plan=ROOT/"PLAN.md"
    lines=plan.read_text(encoding="utf8").splitlines()
    for i,line in enumerate(lines):
        if line.startswith(f"| CP{n} |"):
            fields=line.split("|")
            fields[3]=f" {score:.2f} "
            fields[7]=" 本地已验证并打包，线上待核分 "
            lines[i]="|".join(fields)
    in_checkpoint=False
    for i,line in enumerate(lines):
        if line.startswith("### CP"):
            in_checkpoint=line.startswith(f"### CP{n}：")
        elif line.startswith("## "):
            in_checkpoint=False
        if in_checkpoint and line.lstrip().startswith("- [ ]"):
            if "提交核对线上成绩" in line:
                lines[i]=line.replace("归档 `results.zip` 并提交核对线上成绩","提交已归档的 `results.zip` 并核对线上成绩")
            else:
                lines[i]=line.replace("- [ ]","- [x]",1)
    lines+=["",f"### CP{n} 验证与归档","",f"400 图 AP50 为 {100*report['metrics']['map50']:.2f}，"
            f"AP75 为 {100*report['metrics']['map75']:.2f}，mAP50–95 为 {score:.2f}。"
            f"[逐类指标与请求耗时]({cp}-val.json)"]
    if n in (2,3):
        lines+=["","| 配方 | mAP50–95 | AP75 | 截断数 |","|---|---:|---:|---:|"]
        for t in doc["trials"]:
            lines.append(f"| {t['model']} | {100*t['metrics']['map50_95']:.2f} | {100*t['metrics']['map75']:.2f} | {t['truncated']} |")
    if n==2:
        lines+=["","| 配方 | 小目标 AP | 五个稀有类平均 AP | 平均请求秒数 | 训练组/秒 | 峰值 GiB |","|---|---:|---:|---:|---:|---:|"]
        for row in read(out/"size-analysis.json")["trials"]:
            lines.append(f"| {row['model']} | {100*row['small']['map50_95']:.2f} | {100*row['rare_mean_ap']:.2f} | {row['mean_request_seconds']:.2f} | {row['train_images_per_second']:.2f} | {row['peak_allocated_gib']:.2f} |")
        lines.append("小目标按原始可见光图像中框面积小于 1,024 像素统计，逐类框数和 AP 见归档中的 size-analysis.json。")
    if n==3:
        suspicious=sum(row["high_suspicion"] for row in read(out/"labels.json").values())
        lines.append(f"训练集 1,600 图中有 {suspicious} 张进入高疑样本名单。")
        lines+=["","| 配方 | 训练期间平均损失 | 轮末 400 图验证损失 | 峰值显存 GiB |",
                "|---|---:|---:|---:|"]
        for trial in doc["trials"]:
            logs=read(out/f"{trial['model']}-training.json")
            mean_loss=sum(step["train_loss"] for step in logs)/len(logs)
            lines.append(f"| {trial['model']} | {mean_loss:.4f} | {logs[-1]['val_loss']:.4f} | {logs[-1]['peak_allocated_gib']:.2f} |")
        lines.append("训练损失取一轮内各次参数更新的均值，验证损失用轮末权重计算。")
    if n==4:
        before=read(out/"sft-precision.json")
        lines.append(f"在坐标置信度 ≥0.25 时，SFT 基线的验证 Precision@75 为 {before['precision']*100:.2f}%（{before['true_positives']}/{before['predicted']}）。按分数取前 400 框时为 {before['budget_precision']*100:.2f}%。")
        for t in read(out/"validation-curve.json"):
            lines.append(f"- {t['model']} 的 AP75 为 {t['metrics']['map75']*100:.2f}，mAP50–95 为 {t['metrics']['map50_95']*100:.2f}，相同阈值的 Precision@75 为 {t['validation_precision75']['precision']*100:.2f}%（{t['validation_precision75']['true_positives']}/{t['validation_precision75']['predicted']}），前 400 框为 {t['validation_precision75']['budget_precision']*100:.2f}%。")
    if n==5:
        cal=report["calibration"]
        lines.append(f"原图仅坐标排序的 mAP50–95 为 {100*cal['coordinate_only']['map50_95']:.2f}，类别与坐标直接相乘为 {100*cal['uncalibrated_product']['map50_95']:.2f}。")
        lines.append(f"已对齐 {cal['reference_count']} 个预测框的类别词元分数，其中 {cal['reference_below_099']} 个低于 0.99。")
        lines.append(f"单模型校准、镜像融合与跨架构融合的 mAP50–95 依次为 {report['single']['map50_95']*100:.2f}、{report['tta']['map50_95']*100:.2f} 和 {score:.2f}。")
    if n==6:
        lines.append(f"2,000 张折外 VLM 的 mAP50–95 为 {report['oof2000_vlm']['map50_95']*100:.2f}。共同 400 图使用每图所属留出折，Test1000 使用五折融合。")
        comparison=read(out/"ensemble-comparison.json")
        lines.append(f"在共同 400 图上，固定检测器与校准参数，历史模型、单个留出折模型、两者融合的 mAP50–95 依次为 {comparison['historical']['map50_95']*100:.2f}、{comparison['fold']['map50_95']*100:.2f}、{comparison['pair']['map50_95']*100:.2f}。两个视觉语言模型训练时均未见对应的验证图。五折同时用于 Test1000 的成绩仍需线上评测。")
    plan.write_bytes(("\n".join(lines)+"\n").encode())
    if n==6:
        git("add","--","WEVIS.md")
    if n in (3,6):
        git("add","--","collect_checkpoint.py")
    git("add","--","PLAN.md",report_path.name)
    git("diff","--cached","--check")
    git("commit","-m",f"{cp}: {summary} (val mAP50-95={score:.2f})")
    rev=git("rev-parse","--short","HEAD")
    subprocess.run([sys.executable,str(ROOT/"archive_checkpoint.py"),cp,rev,str(out),
                    "--test-visible",str(args.test_visible)],cwd=ROOT,check=True)
    dest=ROOT.parent/"resultszip"/f"feat-wevis2-enhance-{rev}"/cp
    for name in extra:
        (dest/name).write_bytes((out/name).read_bytes())
    lines=plan.read_text(encoding="utf8").splitlines()
    for i,line in enumerate(lines):
        if line.startswith(f"| CP{n} |"):
            fields=line.split("|")
            fields[5]=f" `{rev}` "
            fields[6]=f" `{dest.parent.name}/{cp}` "
            lines[i]="|".join(fields)
    plan.write_bytes(("\n".join(lines)+"\n").encode())
    git("add","--","PLAN.md")
    git("commit","-m",f"{cp}: 登记提交包与验证报告路径 (val mAP50-95={score:.2f})")
    print(dest,flush=True)


if __name__=="__main__":
    main()
