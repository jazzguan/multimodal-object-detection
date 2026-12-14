"""Create an auditable submission archive with training code, learned trees and image evidence."""
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
from cp22_data import ROOT,WV,BUILD,sha,dump
from package_cp25 import NAME,RANK_PATH,load_json
from review_cp24 import cell


def build_review(name,extra,method,program,extra_run,*,include_ranker=True):
    folder=BUILD/name; manifest=load_json(folder/'manifest.json')
    out=ROOT/'work/review'/name; out.mkdir(parents=True,exist_ok=True)
    assert sha(folder/'results.zip')==manifest['result_sha']
    paths=[f for d in ['src','fold0','release','splits'] for f in (WV/d).glob('*') if f.is_file() and f.suffix in ('.json','.py','.cpp','.sh','.gz','.md','.txt','.npy')]
    paths.extend([WV/'README.md',WV/'requirements-replay.txt'])
    files={f.relative_to(ROOT).as_posix():f for f in paths}
    if include_ranker:
        files.update({'wevis/cp24/'+n:RANK_PATH/n for n in ['ranker.json','evidence.npz','RUN.md']})
    files.update(extra)
    pkg=out/(name+'-source.zip')
    with ZipFile(pkg,'w') as z:
        for n,f in sorted(files.items()):
            z.writestr(ZipInfo(n),f.read_bytes(),compress_type=ZIP_DEFLATED,compresslevel=6)
        z.writestr(ZipInfo('RUN.md'),extra_run.encode(),compress_type=ZIP_DEFLATED)
    with ZipFile(pkg) as z:assert z.testzip() is None
    info=method+f'''

**运行**：将本 Notebook 和 {name}-source.zip 放在同一目录。默认 CPU 回放从队内多视图检测输出及原图推理特征开始，按冻结算法重建，不需要测试标签或网络。包内有训练源码与复算所需的模型预测和特征，未包含赛事原图和历史大模型权重。像素级重新训练需另备数据、预训练权重和 GPU，步骤见 RUN.md。

提交包 SHA256：{manifest['result_sha']}。跨平台压缩库可使 ZIP 字节不同，以下程序会检查全部 TXT 文件名和内容，组合 SHA256 应为 {manifest['submission_txt']}。'''
    code=f'''from pathlib import Path
import hashlib, sys, zipfile, subprocess
archive = Path("{name}-source.zip")
assert hashlib.sha256(archive.read_bytes()).hexdigest() == "{sha(pkg)}"
workspace = Path("{name}-replay")
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    z.extractall(workspace)
subprocess.run([sys.executable, "wevis/src/{program}"], cwd=workspace, check=True)
print((workspace/"wevis/build/results.zip").resolve())'''
    dump(out/'main.ipynb',dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python')),
         cells=[cell('markdown','method',info),cell('code','replay',code)]))
    print('REVIEW',out,pkg.stat().st_size,flush=True)


def create():
    more={'wevis/cp25/'+s:BUILD/NAME/s for s in ['manifest.json','edges.npz']}
    method='''# 多模态目标检测 · WeVis CP25

队内合作者：张汇智（VLM 多视图、CP18a 与 WeVis 融合），管锦泽（TM 多模态检测、候选质量排序与边界网络）。

**训练与噪声**：仅使用 Train2000 标签。划分按场景隔离，1,600 张训练图去除重复标签，边界裁入图像。在真实目标框上模拟整体平移和各边不同方向的定位误差。同步裁取对齐的 RGB、红外、深度区域，用传感器随机失活、光度扰动和水平翻转缓解模态噪声。精修器融合冻结的 DINOv3、ResNet18 细节和多模态分支，通过四个边界的注意力投票定位，使用分布监督和稳健回归，保留 192 像素模型第 12 轮的 EMA。

**推理**：以 VLM、TM、CP18a 三路候选融合为起点。质量排序器按训练集验证预测学习 10 个 IoU 阈值下的平均正确匹配比例。定位网络正向和翻转预测取均值，各边残差限制为原边长的 20%，只执行一半，置信度再乘 exp(预测质量 − 1)。测试集只做固定配方推理。

**验证**：以 400 张验证图中不含 TM 的两路结果为对照，排序器按场景五折生成外折分，mAP50–95 从 0.564221 到 0.574108。加 TM 后，对排除了 TM 训练场景的 53 张子集另拟合排序器并排除这些场景，0.586183 到 0.589015。两组有重叠，用于模型选择，不代表独立测试分。'''
    run='''# CP25

CPU: Python 3.10+, NumPy, Pillow. From this folder run python wevis/src/replay_cp25.py. Each base submission is reconstructed before applying learned ranking and edge refinement. The exact features are indexed by sorted image stem and original proposal row. Manifest verification is based on uncompressed TXT files.

GPU retraining: follow wevis/cp24/RUN.md first, then from the archive root run:

    python wevis/src/review_cp24.py
    python wevis/src/train_cp25.py --name dino-edge-v1 --side 192 --batch 48 --lr 0.00085 --seed 2501 --epochs 24
    python wevis/src/cp22_eval.py --two wevis/build/cp22/fold0/two400.json --three wevis/build/cp22/fold0/three53.json --name cp25-e12 --checkpoint wevis/build/cp22/dino-edge-v1/ema12.pt
    python wevis/src/cp25_joint.py --epoch 12
    python wevis/src/package_cp25.py

GPU training is stochastic. The 53-image check is from the 400-image set; never treat these as two independent evaluation sets. Model fitting never uses Test1000 annotations. The official input archive uses only the competition images for inference.
'''
    build_review(NAME,more,method,'replay_cp25.py',run)

if __name__=='__main__':create()
