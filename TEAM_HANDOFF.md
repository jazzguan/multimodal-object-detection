# 队友训练交接

本文记录原检测器的训练与交接。重建官榜 0.617 的 #47 三路融合或 0.614 的 #44 纯 VLM，请先看 [WeVis 复现说明](wevis/README.md)。

## 原检测器方案

官榜 0.557，版本 SALREL-AGREE-54215。核心是原多模态集成 + Co-DETR Swin-T 第8轮 query/ROI + DEIM 小人框损失微调第1轮 + Salience ConvNeXt-L 第1轮小框增补。
所有路径和精确参数见 candidate-manifest.json、对应验证报告和 work/review/SALREL-AGREE-54215/main.ipynb。

## 在另一台机器继续

先安装上游代码到 work/external 指定目录，并运行 git checkout 固定到 upstream-revisions.json 的提交。大模型权重按 checkpoints.sha256 放到相同相对路径。
配置中的 D:/NN 替换成克隆目录。PowerShell 排队脚本带本机 GPU 检查和进程 ID，换机后需先检查等待逻辑。

DEIM 训练入口 work/run_deim_small_person_training.py，配置 work/deimv2-l-small-person-relative896-e4-v1/config.yml。
Co-DETR 训练入口 work/run_codetr_training.py，配置 work/codetr-swint3x-896-e8-v1/config.py，断点续训使用 --resume-from。
Salience 入口 work/train_salience_convnext.py，训练保存检测分支，重载必须同时提供官方 backbone 权重，参考 work/export_salience_predictions.py。
Cascade 入口 work/run_cascade_trial.ps1，首次需实机 CUDA 预检。

## 验证与提交

使用 work/evaluate_codetr_agreement.py 对比当前最佳清单；不改动验证划分。work/package_codetr_supplement.py 制包，work/build_codetr_review.py 生成评阅源码和 Notebook。
本地通过不代表官榜提升。参考最新日志里的复现实验与回退结论。

## 大文件

数据从课程数据集下载。训练权重需要另外传输，checkpoints.sha256 保存当前最佳所需权重及校验和。未拿齐这些权重前，无法完整复现最佳集成。
