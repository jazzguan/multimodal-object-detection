"""Assemble a replayable course notebook from one immutable CP36 manifest."""
from pathlib import Path
import argparse,json
from cp22_data import BUILD,ROOT,WV,dump,sha
from review_cp25 import build_review


def create(name):
    folder=BUILD/name;obj=json.loads((folder/'manifest.json').read_text())
    assert obj['name']==name
    fields=['manifest.json','detector.json.gz','decision.json']
    if 'edges' in obj:fields.append('edges.npz')
    extra={'wevis/cp36/'+s:folder/s for s in fields}
    extra['competition.py']=ROOT/'competition.py'
    for f in ['manifest.json','detector.json.gz','edges.npz']:
        if f in fields and f!='manifest.json':assert sha(folder/f)==obj['edges' if f=='edges.npz' else 'detector']
    h=obj['detector_config'];v=obj['view_config'];settings=obj['settings'];mix=obj['mix']
    val=obj['validation'];epoch_views=', '.join(v['views']);method=obj['method']
    mode=''
    if mix['move']:
        mode+=f"对原融合框与 H2 的逐边差值，使用独立的 256 像素 DINOv3、ResNet18 及三模态细节网络复核，方向相同才移动，并限制位移和不确定度。四路融合后按类别与 IoU 一对一匹配，以 {mix['move']:.2f} 为上限向复核坐标插值。"
    if mix['rank']:
        mode+=f"按 CP24 验证预测训练的质量模型校正配对候选的置信度，校正倍率使用 {mix['rank']:.2f} 次幂。"
    if mix.get('add',1.)!=1.:mode+=f"对无匹配的新增候选另乘 {mix['add']}。"
    summary=f'''# 三模态目标检测 · {name}

团队：管锦泽（TM、三模态 H2-DETR、边界复核与融合）、张汇智（WeVis 多视图、CP18a、原融合）。

### 方法

以团队 #47 为起点，把 H2-DETR（{h['model'].upper()}）作为独立检测器加入。RGB 经预训练的层级混合视觉骨干，红外、深度及深度有效性掩码组成传感器支路，经三个分辨率的门控残差连接融合。训练中按相同几何变换裁剪、翻转三种模态，以传感器随机失活、光度扰动与有效性掩码处理模态噪声。训练标签去除重复框并裁入图像边界，预测时抑制跨类别重复框，利用独立检测器间的一致性控制错误候选的影响。使用公开 COCO 初始化和赛题训练数据，新增检测器按场景划分的 1,600 张图训练，Fold 0 的 400 张图用于验证。测试集只用于固定配置的推理。

### 推理

H2 输入视图：{epoch_views}。先融合 H2 各视图，再按分数阈值 {settings['cut']}、幂指数 {settings['power']} 过滤和校准 H2。VLM、TM、CP18a、H2 四路权重分别 1.5、1、{settings['cpw']}、{settings['weight']}，同类加权框融合 IoU 阈值为 {settings['threshold']}，面积指数为 0.05。{mode}

### 验证（mAP50–95）

400 图按场景隔离，使用 VLM 与 Fold 0 单折 CP18a 作原始对照；53 图为排除了 TM 训练场景的三路子集。两组互相重叠，模型选择可能使结果偏乐观。下表是本地验证结果，不能表述为正式成绩。

|验证口径|原融合|当前融合|相对 CP24 去除无人机类后增量|
|---|---:|---:|---:|
|400 图|0.564221|{val['two400']['metrics']['map50_95']:.6f}|{val['two400']['no_uav']:+.6f}|
|53 图|0.586183|{val['three53']['metrics']['map50_95']:.6f}|{val['three53']['no_uav']:+.6f}|

结果为 1,000 个同名 TXT、{obj['boxes']} 个检测框，每图最多 100 个框，坐标采用归一化中心点与宽高。'''
    commands=[]
    for view in v['views']:
        ck,key=view.split('/')
        args='--batch 4 --cut .002 --top 100' if v.get('full_image') else '--batch 2'
        cmd=f"python wevis/src/cp30_views.py --name {h['name']} --checkpoint {ck} --views {key} {args}"
        commands.append(cmd)
    if v.get('full_image'):pool=''
    else:
        pool=f"python wevis/src/cp34_pool.py --name {h['name']} --key {obj['key']} --views {' '.join(v['views'])} --weights {' '.join(map(str,v['weights']))} --threshold {v['threshold']}"
    views='\n'.join(commands);testviews='\n'.join(c+' --test' for c in commands)
    run=f'''# Replaying {name}

CPU: Python 3.10+, NumPy and Pillow. After extracting the source package run:

    python wevis/src/replay_cp36.py

The script first verifies the original team release. Next it reconstructs VLM and CP18a inputs and the new four-family ensemble. It consumes image-derived model evidence (including the H2 proposals) without reading any training or test images. The model, family weights, thresholds, validation results, source hashes and archive hashes are recorded in wevis/cp36/manifest.json. Test images were never used for fitting. Pretrained networks, original training data and private account data are not part of this archive.

## GPU workflow

Follow wevis/cp24/RUN.md to train the baseline ranker and create its inputs; export with python wevis/src/review_cp24.py. Prepare the official H2-DETR release from https://github.com/Intellindust-AI-Lab/H2-DETR at work/external/h2-official/H2-DETR-main and its COCO checkpoint at work/external/h2-official/h2detr_{h['model']}.pth (SHA256 {h['weight_sha']}). The class remapping, gated sensor adapter and training procedure are in cp30_h2.py, cp30_data.py and train_cp30.py. In a fresh training tree, after preparing the data:

    python wevis/src/train_cp26.py --name scaled26-v1 --side 256 --epochs 18 --batch 48 --seed 2604 --lr .00072
    python wevis/src/cp22_eval.py --two wevis/build/cp22/fold0/two400.json --three wevis/build/cp22/fold0/three53.json --name cp26-e18 --checkpoint wevis/build/cp22/scaled26-v1/ema18.pt
    python wevis/src/train_cp30.py --name {h['name']} --model {h['model']} --seed {h['seed']} --epochs {h['epochs']} --width {h['width']} --height {h['height']} --fold {h['fold']}

To retain intermediate EMA states, run cp36_track.py --name {h['name']} --start 1 during training. Reconstruct validation predictions and freeze before test inference:

~~~
{views}
{pool}
python wevis/src/package_cp36.py decision --name {h['name']} --key {obj['key']} --weight {settings['weight']} --method {method} --output {name}
{testviews}
python wevis/src/package_cp36.py package --output {name}
~~~

Numerical differences between hardware and random training runs are possible. The packaged CPU replay, rather than GPU retraining, is the exact reconstruction of the given submission.
'''
    build_review(name,extra,summary,'replay_cp36.py',run)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('name');create(p.parse_args().name)
