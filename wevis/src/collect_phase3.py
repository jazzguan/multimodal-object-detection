"""Collect a finished Phase 3 checkpoint from its isolated DGX run and archive a promoted model."""
import argparse
import json
import socket
import time
import subprocess
import sys
from pathlib import Path


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkpoint", choices=["cp12a", "cp12b", "cp13a", "cp13b"])
    cli.add_argument("--host", default="dgx")
    cli.add_argument("--test-visible", type=Path, required=True)
    args = cli.parse_args()
    cp = args.checkpoint
    root = Path(__file__).resolve().parent
    track = cp[:4]
    branch = {"cp12": "feat/cp12-cross-family", "cp13": "feat/cp13-wevis-scale"}[track]
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root, text=True, encoding="utf8").strip()
    if git("branch", "--show-current") != branch:
        raise ValueError(f"Expected {branch}")
    out = root/"runs"/"collected"/cp
    out.mkdir(exist_ok=True, parents=True)
    opts = ["-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=10"]
    settings = subprocess.check_output(["ssh", "-G", args.host], text=True)
    config = dict(line.split(" ", 1) for line in settings.splitlines() if " " in line)
    if config.get("hostkeyalias") and config.get("addressfamily") == "inet6":
        for attempt in range(3):
            try:
                addr = socket.getaddrinfo(config["hostname"], None, socket.AF_INET6, socket.SOCK_STREAM)[0][4]
                numeric = socket.getnameinfo(addr, socket.NI_NUMERICHOST)[0]
                opts += ["-o", f"HostName={numeric}"]
                break
            except OSError:
                time.sleep(1)
    def fetch(name):
        remote = f"{args.host}:wevis-{track}/runs/{cp}/{name}"
        tmp = out/(name+".partial")
        for attempt in range(3):
            transfer = subprocess.run(["scp", "-q", *opts, remote, str(tmp)])
            if transfer.returncode == 0:
                break
            if transfer.returncode != 255 or attempt == 2:
                transfer.check_returncode()
            time.sleep(2**attempt)
        tmp.replace(out/name)
    def read(name):
        return json.loads((out/name).read_text(encoding="utf8"))
    for name in ("selected.json","val-400.json","ablation.json"):
        fetch(name)
    chosen = read("selected.json")
    if chosen["passed"]:
        fetch("results-summary.json")
        fetch("results.zip")
    report = read("val-400.json")
    if report["count"] != 400 or len(report["seconds_by_image"]) != 400:
        raise ValueError("Missing Fold 0 records")
    trial = read("ablation.json")[chosen["name"]]
    if trial["passed"] != chosen["passed"]:
        raise ValueError("Promotion flag differs from the ablation")
    recorded = next(r for r in trial["comparisons"] if r["weight"] == trial["weight"])
    if recorded["metrics"] != report["metrics"]:
        raise ValueError("Final Fold 0 report differs from the selected trial")
    tracked = [f"{cp}-val.json", f"{cp}-ablation.json"]
    for name, src in zip(tracked, ["val-400.json","ablation.json"], strict=True):
        (root/name).write_bytes((out/src).read_bytes())
    if track == "cp12":
        fetch("smoke.json")
        smoke = read("smoke.json")
        smoke.pop("records")
        tracked.append(f"{cp}-smoke.json")
        (root/tracked[-1]).write_text(json.dumps(smoke, ensure_ascii=False, indent=2)+"\n", encoding="utf8")
    score = report["metrics"]["map50_95"] * 100
    title = f"### {cp.upper()} Fold 0 实测"
    plan = root/"PLAN.md"
    text = plan.read_text(encoding="utf8")
    if title not in text:
        decision = "通过全量训练门槛，已完成 Test1000 推理。" if chosen["passed"] else "未过全量训练门槛，本轮止于 Fold 0。"
        text += (f"\n{title}\n\n选中 `{chosen['name']}`。单模型 mAP50–95 为 "
                 f"{trial['single']['map50_95']*100:.2f}，融合为 {score:.2f}，"
                 f"相对配对基线变化 {trial['gain']*100:+.2f} 个百分点。{decision}"
                 f"[400 图验证报告]({tracked[0]}) · [消融对照]({tracked[1]})\n")
        with plan.open("w", encoding="utf8", newline="\n") as file:
            file.write(text)
    tracked.append("PLAN.md")
    if git("status", "--porcelain", "--", *tracked):
        git("add", "--", *tracked)
        git("commit", "--only", "-m", f"{cp}: record {chosen['name']} (val mAP50-95={score:.2f})", "--", *tracked)
    commit = git("log", "-1", "--format=%H", "--", tracked[0])
    if chosen["passed"]:
        subprocess.run([sys.executable, str(root/"archive_checkpoint.py"), cp, commit, str(out),
                        "--test-visible", str(args.test_visible), "--label", cp+"-"+chosen["name"]], check=True)
    print(f"{cp} {commit[:7]} Fold 0 {score:.2f}, promoted={chosen['passed']}")


if __name__=="__main__":
    main()
