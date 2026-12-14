# CP21b 微调参数与推理

基座为 [tencent/WeVisOne-VL-4B](https://huggingface.co/tencent/WeVisOne-VL-4B/tree/6b44a45873b4bbc7dca383922504430dc60eca23)，使用修订版 `6b44a45873b4bbc7dca383922504430dc60eca23`。本包提供第 6 轮训练结束时的 FP32 参数、处理器和推理配置。基座模型需要另备。无需加载训练检查点或优化器。

| 权重文件 | 训练数据 | 适用场景 |
| --- | --- | --- |
| `cp21b-fold0.safetensors` | 排除 [val400.txt](../fold0/val400.txt) 后的 1,600 张 | 在这 400 张图上评估新模型或新融合方法 |
| `cp21b-full.safetensors` | 完整 Train2000 | Test1000 推理。它见过 Fold 0，不能用来评估这 400 张图的泛化能力 |

## 下载权重

在 [CP21b 第 6 轮 Release](https://github.com/jazzguan/multimodal-object-detection/releases/tag/cp21b-epoch6) 中选择需要的权重，保存到本目录。已克隆仓库的成员可以在仓库根目录执行以下命令。只做验证时可跳过第二条下载命令。

```bash
cd wevis/cp21b
gh release download cp21b-epoch6 -R jazzguan/multimodal-object-detection -p cp21b-fold0.safetensors
gh release download cp21b-epoch6 -R jazzguan/multimodal-object-detection -p cp21b-full.safetensors
```

合并脚本会自动检查权重哈希，亦可查看 [SHA256SUMS.txt](SHA256SUMS.txt)。未克隆仓库时可下载同一 Release 中的 `cp21b-tools.zip`，解压后按照压缩包内的说明操作。

## 重建模型

在本目录运行。以 Fold 0 为例，先准备 PyTorch、safetensors、NumPy 和 Pillow。基座已在本地时可以跳过下载步骤。下载命令需安装 Hugging Face CLI。

```bash
hf download tencent/WeVisOne-VL-4B --revision 6b44a45873b4bbc7dca383922504430dc60eca23 --local-dir ./base
python merge_cp21b.py --base ./base --stage fold0 --output ./merged-fold0
```

把权重放在本目录，也可用 `--weights` 指定路径。全量版用 `--stage full --output ./merged-full`。脚本在 CPU 上合并，输出目录必须尚未创建，每套需约 9.7 GB 可用磁盘空间。只验证时用 `--verify-only` 替换 `--output ./merged-fold0`。脚本先核对基座和微调文件的 SHA-256，再对照训练时保存的 BF16 模型逐个校验 714 个张量。输出模型文件的容器元数据可以与原版不同。

## 推理

使用 Linux 和兼容的 CUDA、vLLM 环境。训练机版本与参数见 [inference.json](inference.json)，训练超参数见 [fold0.json](fold0.json) 与 [full.json](full.json)。服务默认仅监听本机 18571 端口。原配置预留 16 GiB KV 缓存，显存不足时需降低 [serve_wevis.sh](../src/serve_wevis.sh) 中的缓存和并发上限。

```bash
bash ../src/serve_wevis.sh ./merged-fold0 cp21b-val400
```

等服务就绪后，在另一个终端从同一目录运行。数据根目录下应有 `Train2000/{visible,infrared,depth}` 或 `Test1000/{visible,infrared,depth}`。先加 `--limit 2` 可做小样本试跑。输出目录必须为新目录。

```bash
python infer_cp21b.py --stage fold0 --data /path/to/data --output ./pred-val400
```

全量推理时换用以下两条命令，服务端与客户端仍分开运行。

```bash
bash ../src/serve_wevis.sh ./merged-full cp21b-test1000
python infer_cp21b.py --stage full --data /path/to/data --output ./pred-test1000
```

输入顺序为可见光、红外、深度。可见光长边上限 1920，两个传感器长边上限 896，不放大小图。红外和深度使用随包提供的伪彩色查找表。正常类序、镜像、反向类序分别输出 `highres.json`、`mirror.json`、`reverse.json`。解析时将坐标打分乘以目标存在分数，再按三视图等权、IoU 0.55 融合为 `merged.json`。键为图像 ID，每行是 `[class_id, cx, cy, width, height, score]`，中心坐标和宽高相对原图归一化。

这里只生成 CP21b 自身的预测。#47 使用三个独立视图与历史 VLM 池融合，随后做 CP9 校准、队友检测器和 CP18a 融合。不要把本包的 `merged.json` 当作已校准的 #47 VLM 输入。使用原记录回放，Fold 0 三视图融合 mAP50–95 为 0.47264298。

## 参数结构与核验

- 每套包含 36 层语言模型自注意力的 q、k、v、o 投影。每个投影有 `lora_A.weight` 和 `lora_B.weight` 两个矩阵，共 288 个 FP32 张量，rank 16，更新为 `W + 2 * B @ A`。
- 视觉侧是 `model.visual.merger` 和 3 个 `model.visual.deepstack_merger_list` 模块，共 24 个 FP32 全量参数张量，直接替换基座相应参数。仅加载注意力 LoRA 会漏掉这些更新。
- 这是自定义 Safetensors 格式。为精确还原原始 CUDA 合并的 BF16 末位，额外保存了少量 `round_index` 与 `round_value`。脚本按固定顺序在 CPU 上合并，再应用这些舍入修正。继续训练时只取 LoRA 和视觉参数，更新权重后不再使用旧修正。
- 合并脚本已在原基座上通过两套 714 张量校验。历史 4,200 份模型响应的后处理也已回放，三视图和融合框逐项一致。本次没有重新运行 GPU 生成，不同 vLLM 或 GPU 环境不保证逐 token 一致。
