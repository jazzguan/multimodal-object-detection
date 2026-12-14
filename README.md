# 多模态目标检测竞赛

**CP21b 微调权重**　[下载 Fold 0 和全量权重](https://github.com/jazzguan/multimodal-object-detection/releases/tag/cp21b-epoch6) · [模型加载和三视图推理](wevis/cp21b/README.md)。评估预留的 400 张图时请使用 Fold 0 版。

官榜最佳 **0.617** 来自 #47 三路融合。纯 WeVis 方案 #44 为 **0.614**。按 [WeVis 复现说明](wevis/README.md) 可直接用 CPU 从已保存的模型预测重建两份提交包，无需下载数据集和权重。各版本分数及校验值见 [提交记录](wevis/reports/scores.tsv)。

验证新模型增益时请看 [WeVis Fold 0 预测、划分与评估命令](wevis/fold0/README.md)。先确认训练清单与这 400 张验证图的场景隔离。

## 原检测器方案

SALREL-AGREE-54215 官榜成绩为 0.557。下文和 [训练交接](TEAM_HANDOFF.md) 介绍这套检测器方案。训练、推理、融合及提交材料详见 logs/score-history.md 与 logs/2026-11-21-冲分循环.md。

## 队友接手

1. 克隆本私有仓库，阅读 TEAM_HANDOFF.md。
2. 从课程 AI Studio 下载 Train2000、Test1000，按 data/Train2000/{visible,infrared,depth,labels} 和 data/Test1000/{visible,infrared,depth} 放置。
3. 准备相应 Python/CUDA 环境和下文列出的上游代码。当前配置使用 D:/NN 路径，换机器需修改配置路径。
4. 当前最佳权重、虚拟环境和数据体积大，需通过仓库 Release 或队内文件传输另行获取。仓库中的权重清单可检查完整性。

## 训练环境

- DEIMv2 / Salience 使用 Python 3.10、PyTorch 2.6.0+cu124。
- Co-DETR / Cascade 使用 Python 3.10、PyTorch 2.1.2+cu121、TorchVision 0.16.2、MMCV-full 1.7.2。
- Salience 额外依赖 fvcore、iopath、yacs、astunparse。Cascade 额外依赖 mmcls 0.25.0。
- 自带 baseline 是项目使用的 Ultralytics 修改版。请保留其多模态读取逻辑。

## 结果

work/candidates/SALREL-AGREE-54215/candidate-manifest.json 保存原检测器配置、权重路径、验证分和结果包哈希。
验证使用固定 400 张图。Test1000 用于最终推理。详细实验记录保留失败实验，接手前请查看最新日志。
