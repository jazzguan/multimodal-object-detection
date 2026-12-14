# WeVis 多模态检测与融合

**CP21b 微调权重**　[下载 Fold 0 和全量权重](https://github.com/jazzguan/multimodal-object-detection/releases/tag/cp21b-epoch6) · [模型加载和三视图推理](cp21b/README.md)。评估预留的 400 张图时请使用 Fold 0 版。

要验证新检测器的增益，请先下载 [Fold 0 验证预测与图名](fold0/README.md)，按 400 张两路基线划分训练集。该目录包含已校准的 CP21b 融合预测和 CP18a Fold 0 预测。

## 用 CPU 重建两份提交

在仓库根目录执行以下命令。建议用独立的 Python 3.12 环境。默认实现只依赖 NumPy 和 Pillow，无需 GPU、编译器、图像或模型权重。

```bash
python -m pip install -r wevis/requirements-replay.txt
python wevis/src/replay_release.py
```

| 提交 | 官榜 | 预测框 | 生成文件 |
| --- | ---: | ---: | --- |
| #47 三路融合 | **0.617** | 38,923 | `wevis/build/47/results.zip` |
| #44 纯 VLM | **0.614** | 11,535 | `wevis/build/44/results.zip` |

脚本会校验输入文件，按冻结参数重新融合、排序和打包，再核对每个 ZIP 内 1,000 个 TXT 的文件名与内容。输出 `identical ZIP` 表示整个文件的 SHA-256 也与原提交一致。不同压缩库可能产生 `identical TXT, ZIP container differs`，此时 TXT 内容仍然一致。TXT 校验失败会中止写入。脚本只在本地生成文件，不会提交到比赛平台。

可选的 C++17 实现使用同一套预测和参数。需要 g++，也可以通过环境变量 `CXX` 指定兼容的编译器。

```bash
python wevis/src/replay_release.py --native --output wevis/build/native
```

## 如何得到 #47

1. 从 [release](release/) 读取 22 份压缩预测、图像尺寸及 [冻结参数和校验值](release/recipe.json)。每份预测按图像 ID 索引，行格式为类别、归一化中心坐标 x 和 y、宽、高、置信度。输入含 20 路 VLM 视图、队友检测器及 CP18a 三折集成的输出。已过滤低于固定阈值的检测器框。
2. #44 使用旧 VLM 池、CP16a 和 CP21a 视图，按分辨率和框面积选择来源，执行加权框融合（WBF）。保留每张图的前 100 框，再按面积调整分数，指数为 0.20。
3. #47 在 VLM 池中加入 CP21b 的高分辨率、镜像、反向提示三个视图。对融合结果做分位数校准，再按 1.5、1、0.5 的权重合并 VLM、队友检测器和 CP18a，IoU 阈值为 0.70。最后按面积调整分数，指数为 0.05。

[原始打包审计](reports/release-47.md) 记录了 #47 的 q99 比值 1.42，低于预设的 1.50，触发人工复核。这里保留当时的参数和复核记录。复现脚本核对已提交文件的内容，新增候选仍需单独评估。

## 查看实验记录

- [47 次提交记录](reports/scores.tsv) 列出版本、官榜分、本地分、验证集规模和提交包 SHA-256。不同验证集的本地分不能直接横向比较。
- [CP21b 验证](reports/validation.md) 记录了场景分组、交叉验证和消融。纯 VLM 用 Fold 0 的 400 张图。历史三路融合用的 77 和 29 张子集存在场景重叠风险，排除与队友训练集共享场景的样本后分别剩 53 和 25 张。
- [面积重排](reports/area.md)、[对称权重](reports/symmetric-weights.md)、[质量重排](reports/quality-reranking.md) 和 [上限分析](reports/oracle.md) 记录了其他尝试。报告中的提交号和历史目录指向当时的实验环境。

## 继续训练与评估

复现上述 ZIP 从模型预测开始。重训需要另备课程原始数据、模型权重、上游模型代码和训练环境。完整的历史训练目录、验证缓存及其所有中间模型均未随仓库分发。

先按[仓库说明](../README.md)将 Train2000 和 Test1000 放到仓库根目录的 `data/`。训练及历史分析脚本以 `wevis/src` 为工作目录。以下命令适用于已安装 PyTorch、NumPy 和 Pillow 的 Linux 环境，创建软链接前请确认本地没有同名数据目录。

```bash
cd wevis/src
ln -s ../../data data
python grouped_folds.py
python export_cp6_coco.py
```

[固定场景划分](splits/groups.json) 包含 2,000 张训练图、1,550 个场景组。生成的 `runs/cp6-folds/groups.json` 应与它一致。COCO 导出会再次检查每折的 1,600 张训练图和 400 张验证图之间没有场景交叉。

| 模块 | 入口及依赖 |
| --- | --- |
| VLM | [train_wevis.py](src/train_wevis.py) 实现 LoRA 和视觉投影层训练。[run_cp21a.py](src/run_cp21a.py) 和 [run_cp21b.py](src/run_cp21b.py) 组织训练及多视图推理。需要本地 WeVisOne 模型、Transformers、vLLM 和 CUDA。先核对 [run_cp8a.py](src/run_cp8a.py) 的模型与解释器位置，以及 [serve_wevis.sh](src/serve_wevis.sh) 的服务参数。 |
| 检测器 | [train_cp17a.py](src/train_cp17a.py)、[train_cp17b.py](src/train_cp17b.py) 分别训练 DEIMv2 和 YOLO。环境变量 `CP17_ASSETS` 默认指向源码目录，其下放置 `coco/` 和 `pretrained/`。预训练文件为 `deim-l-config.json`、`deim-l.safetensors` 和 `yolo11x.pt`。可用 `CP17_DEIM` 指定 DEIMv2 源码路径。[CP17b 试训](src/run_cp17b_gate12.py) 是单 GPU 实验，未用于 #47。 |
| 切片和融合 | [run_cp18a.py](src/run_cp18a.py) 负责检测器切片推理。[cp20_cp21a.py](src/cp20_cp21a.py) 实现 VLM 池，[cp20_cp21a_validate.py](src/cp20_cp21a_validate.py) 实现跨模型融合。[replay_release.py](src/replay_release.py) 是本次交接的可独立运行入口。 |

历史实验脚本还会读取 `runs/`、`module_registry/`、`../teammate/` 和 `../resultszip/`。部分训练脚本依赖 Linux 文件锁和 `nvidia-smi`。只有从训练机取回实验结果时才需要配置 `collect_*.py` 中的 SSH 别名。

## 运行测试

在仓库根目录执行以下命令。完整 CPU 测试包含 C++ 融合，需要 g++ 或兼容编译器。缺少历史验证缓存时有 3 项集成测试会跳过。若只验证纯 Python 重建，可将最后一行换为 `python -m pytest -q tests/cpu/test_release.py`。

```bash
cd wevis
python -m pip install -r requirements-test.txt
python -m pytest -q -rs
```

训练侧测试单独运行。在 `wevis/` 下使用安装了 PyTorch、TorchVision、safetensors 和 Ultralytics 的环境，执行 `PYTHONPATH=src python -m unittest discover -s tests/training -v`。本次本地测试使用 PyTorch 2.8.0、TorchVision 0.23.0 和 Ultralytics 8.3.161。部分测试还需要历史预测、离线分词器或训练模型。
