# WeVis Fold 0 验证预测

验证新检测器能否带来增益时，建议在同一批 400 张图上比较 **VLM + CP18a** 与 **VLM + 新检测器 + CP18a**。两路基线的 mAP50–95 为 **0.56422113**。#47 的本地 **0.63284503 只来自历史 29 张图**，仅作复核参考。

## 先确定训练范围

- [val400.txt](val400.txt) 是预留的 400 张验证图，覆盖 310 个场景组。[train1600.txt](train1600.txt) 是可用的其余 1,600 张训练图。每行一个原始可见光文件名，包含扩展名。换机器或改过图像格式时请按文件名去掉扩展名后的 ID 匹配，保留前导零。
- [images.json](images.json) 按 ID 提供原文件名、宽高、场景组和内层折号。`inner_fold` 仅用于这 400 张图内部的五折评估。完整划分见 [groups.json](../splits/groups.json)。
- 仓库原有的 `work/splits/train.txt` 与 WeVis Fold 0 重合 **323 张、258 个场景组**。请用实际的训练清单检查。若权重或伪标签已用过这些验证场景，仅在后续微调时剔除它们仍无法得到独立评估。

## 直接接入融合

优先读取 [vlm_cp21b_cp9_val400.json](vlm_cp21b_cp9_val400.json) 和 [cp18a_val400_xc.json](cp18a_val400_xc.json)。前者**已做一次 CP9 分数校准**，后者**已做一次跨类别软抑制**。两份文件都没有做最终面积重排。

所有预测文件都是 UTF-8 JSON 对象，键为不带扩展名的图像 ID，值为预测框列表，空图用 `[]`。每行是 `[class_id, cx, cy, width, height, score]`。坐标相对原图归一化，中心点从左上角起算，横向除以原宽，纵向除以原高。分数范围为 0 到 1。类别从 0 到 11 依次为 person、boat、animal、seat、sign、bicycle、car、ball、light、garbage can、uav、tricycle。

| 文件 | 内容与分数处理 |
| --- | --- |
| [vlm_cp21b_cp9_val400.json](vlm_cp21b_cp9_val400.json) | #47 的 VLM 输入，8,105 框。旧池、CP16a、CP21a 与 CP21b 三视图先融合，再按 [冻结分位点](../release/recipe.json) 分段线性映射。无需重复校准。 |
| [vlm_cp21b_raw_val400.json](vlm_cp21b_raw_val400.json) | 同一 VLM 池的 WBF 原分，未做 CP9 校准或面积重排，供自行校准。 |
| [cp21b_merged_val400.json](cp21b_merged_val400.json) | 仅 CP21b 的高分辨率、镜像和反向提示三个视图，等权 WBF，IoU 0.55。未做 CP9 校准，单独评估为 0.472643。 |
| [vlm_cp21b_area_val400.json](vlm_cp21b_area_val400.json) | 纯 VLM 对照，原分按面积重排，指数 0.20，未做 CP9 校准。单独评估为 0.547877。 |
| [cp18a_fold0_top150.json](cp18a_fold0_top150.json) | CP18a 单折原始切片融合输出，每图 150 框。与 Test1000 的三折输出分开。 |
| [cp18a_val400_xc.json](cp18a_val400_xc.json) | 上一文件做一次跨类别软抑制后的结果。尚未应用 0.05 阈值或 1.4 次幂。 |
| [two_way_val400.json](two_way_val400.json) | 400 张两路基线最终结果，共 13,690 框。已做指数 0.05 的面积重排，可直接评分。 |
| [tm_val77_cut013.json](tm_val77_cut013.json) | 原队友检测器的历史 77 张预测，已过滤小于 0.013 的分数。仅用于复核历史三路结果。 |

融合顺序与 [cross](../src/cp20_cp21a_validate.py) 一致。CP18a 保留抑制后分数 ≥ 0.05 的框，再将分数取 1.4 次幂。新检测器沿用原队友分支的阈值 0.013、权重 1.0。VLM 和 CP18a 权重分别为 1.5 和 0.5。按类别以 IoU 0.70 做 WBF，每图取前 100 框后，将分数乘以 `(clip(w*h, 0.0001, 0.25)/0.25)^0.05`。验证时保留浮点精度。

## 从仓库根目录运行

校验文件和两路融合不需要图像、标签、编译器或 GPU。将 `my_train.txt` 换成实际训练清单，每行可写文件名、完整路径或 ID。

```bash
python -m pip install -r wevis/requirements-replay.txt
python wevis/src/eval_fold0.py
python wevis/src/eval_fold0.py --train-list my_train.txt
```

用原始 Train2000 标签复算各项分数，并将新模型作为第三路加入两路基线。第二条命令会同时输出相对两路基线的增益，单位为百分点。可选的 `--bootstrap 1000` 按场景配对重采样，输出 95% 区间。

```bash
python wevis/src/eval_fold0.py --labels data/Train2000/labels
python wevis/src/eval_fold0.py --candidate new.val.json --format xyxy --train-list my_train.txt --labels data/Train2000/labels --bootstrap 1000
```

新模型 JSON 必须覆盖全部 400 个 ID。使用仓库 [ensemble.py](../../ensemble.py) 的归一化角点格式 `[class_id, x1, y1, x2, y2, score]` 时选 `--format xyxy`。使用本目录的归一化中心点格式时选 `--format xywh`。评估脚本读取本地文件，不修改训练或预测结果。

## 分数的适用范围

CP21b 采用按场景划分的历史外折配方与固定视图权重。CP9 映射沿用 #45 在 323 张图上拟合的分位点。400 张中有历史选型或校准用图，适合做固定基线上的配对比较。请保留独立验证集确认反复调参后的泛化效果。

[manifest.json](manifest.json) 包含 SHA-256、类别、各口径指标和子集 ID。原检测器与 Fold 0 的共同验证集是 77 张，历史 29 张是其中的子集。按原检测器训练场景进一步剔除后分别剩 53 张和 25 张。新模型在 400 张上的对照不使用原检测器的历史预测。
