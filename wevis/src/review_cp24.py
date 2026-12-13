"""Export numerical model, CPU inputs, training sources and review notebook."""
from package_cp24 import *
from replay_cp24 import score,txt_hash
from zipfile import ZIP_DEFLATED,ZipInfo
from threadpoolctl import threadpool_limits
from tempfile import TemporaryDirectory
import subprocess,hashlib


def export(folder,out):
    train,_,_=load_train()
    X=matrix(train,'all')
    model=fit(X,train['y'],21)
    p,sizes,leg,det=inputs()
    bundle=collect(p,sizes,leg,det,load_json(folder/'test-evidence.json'))
    z=matrix(bundle,'all')
    with ZipFile(BASE) as base,ZipFile(folder/'results.zip') as candidate:
        trees=dict(base=float(model._baseline_prediction.item()),columns=X.shape[1],fraction=.65,
                   input_hash=txt_hash(base),result_hash=txt_hash(candidate),trees=[])
    for stage in model._predictors:
        nodes=stage[0].nodes
        assert not nodes['is_categorical'].any()
        trees['trees'].append([[-1 if n['is_leaf'] else int(n['feature_idx']),float(n['num_threshold']),
                                int(n['left']),int(n['right']),float(n['value'])] for n in nodes])
    np.testing.assert_allclose(score(z,trees),model.predict(z).clip(0,1),rtol=0,atol=1e-12)
    dump(out/'ranker.json',trees)
    np.savez_compressed(out/'evidence.npz',X=z,names=np.asarray(sorted(p)),counts=np.array([len(p[n]) for n in sorted(p)]))


def cell(kind,id,text):
    return dict(cell_type=kind,id=id,metadata={},source=text.splitlines(keepends=True),
                **({} if kind=='markdown' else dict(outputs=[],execution_count=None)))


def make_notebook(root,name,manifest):
    info=f'''# 多模态目标检测 · WeVis CP24

队内合作者：张汇智（WeVis VLM、CP18a 与融合），管锦泽（TM 多模型检测与本次复核排序）。本版从三路融合的候选框出发，在保持类别和坐标不变的条件下，学习每个框在 0.50–0.95 十个阈值上正确匹配的概率均值。仅利用训练集标注及其验证预测拟合排序器。测试图只做固定配方的推理。

**噪声处理**：训练折按场景隔离，去掉完全重复的训练标签，对齐裁剪 RGB、红外和深度。边界头训练时随机丢弃传感器、改变亮度和扰动位置；独立 DINOv3 复核目标与背景。对不可靠的框降低排序，保留原分的 35%。模型融合时先做跨类别软抑制和加权框融合，再利用各模型的一致性、同类邻框及复核头输出来排序。

**验证口径**：Train2000 划分为 1,600 张训练图和 400 张保留图。两路配方在 400 张按场景五折的外折预估 0.564221 → 0.569377。由于 TM 训练范围不同，三路复核另以 53 张不与 TM 训练场景重叠的子集进行，排序器排除其场景后评估 0.586183 → 0.586993。两组有重叠，未作为完全独立的泛化估计。

**回放**：把本 Notebook 与 {name}-source.zip 置于同一目录。以下单元在 Python 3.10+、NumPy、Pillow 上从多视图预测与原图复核特征确定性重建结果，逐文件核对内容。输入包含团队推理缓存、排序树和源码，不包含竞赛原图、测试标注或完整历史大模型权重。若从像素重训，需要原始数据、预训练权重与 GPU 环境，见目录内 RUN.md。提交 ZIP SHA-256：{manifest['result_sha']}。'''
    code=f'''from pathlib import Path
import hashlib, subprocess, sys, zipfile
archive = Path("{name}-source.zip")
assert hashlib.sha256(archive.read_bytes()).hexdigest() == "{sha(root/(name+'-source.zip'))}"
workspace = Path("{name}-replay")
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    z.extractall(workspace)
subprocess.run([sys.executable, "wevis/src/replay_cp24.py"], cwd=workspace, check=True)
print((workspace/"wevis/build/results.zip").resolve())'''
    dump(root/'main.ipynb',dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python')),
                                  cells=[cell('markdown','method',info),cell('code','replay',code)]))


def make_review(folder):
    name=folder.name
    manifest=load_json(folder/'manifest.json')
    assert sha(folder/'results.zip')==manifest['result_sha']
    out=ROOT/'work/review'/name
    out.mkdir(parents=True,exist_ok=True)
    interim=folder/'export'
    interim.mkdir(exist_ok=True)
    with threadpool_limits(limits=2):export(folder,interim)
    (interim/'RUN.md').write_text('''# Reproducibility

Run wevis/src/replay_cp24.py from the archive root. This replays the VLM views and detector outputs, checks #47 content, then runs the final regression trees on the fixed image evidence. No labels are used by this path. The manifest lists the SHA256 of the pretraining model and local models. The source archive does not contain the original dataset or large pretrained models.

## Training from images (CUDA, Python 3.10, torch 2.6, torchvision 0.21, numpy 2.2.6, scipy 1.15.3, scikit-learn 1.6.1, OpenCV and safetensors)

Prepare data/Train2000 and data/Test1000 at root. The RGB/IR/depth directory names are visible, infrared and depth. Put the original DEIMv2 sources under work/external/DEIMv2 and the matching COCO weights in work/external/deimv2-l-coco/model.safetensors. ResNet18 uses torchvision's ImageNet initialization. Start with the provided team module predictions. Run from the archive root, adding python wevis/src/ before each command:

    replay_release.py
    cp22_data.py
    train_cp22.py --name boundary-precision-v2 --precision
    train_cp23.py
    cp22_eval.py --vlm wevis/fold0/vlm_cp21b_cp9_val400.json --detector wevis/fold0/cp18a_val400_xc.json --calibrated --suppressed
    cp23_eval.py --interval combined
    cp24_rank.py
    cp24_interval.py
    package_cp24.py

The GPU pathway is an experiment, may vary across machines, and checks its validation gates before test inference. The CPU pathway replays the actual submitted model. For original module training see wevis/README.md; the historic training environment and original module weights are separate.
''',encoding='utf8')
    files=[f for d in ('src','fold0','release','splits') for f in (WV/d).glob('*') if f.is_file() and f.suffix in ('.json','.py','.cpp','.sh','.gz','.md','.txt','.npy')]
    files.extend([WV/'README.md',WV/'requirements-replay.txt'])
    mapping={f.relative_to(ROOT).as_posix():f for f in files}
    mapping.update({'wevis/cp24/'+n:interim/n for n in ['ranker.json','evidence.npz','RUN.md']})
    mapping['wevis/cp24/manifest.json']=folder/'manifest.json'
    with ZipFile(out/(name+'-source.zip'),'w') as f:
        for n,path in sorted(mapping.items()):
            f.writestr(ZipInfo(n),path.read_bytes(),compress_type=ZIP_DEFLATED,compresslevel=6)
    make_notebook(out,name,manifest)
    print('Review',out,'bytes',(out/(name+'-source.zip')).stat().st_size,flush=True)

if __name__=='__main__':make_review(BUILD/'CP24-R65-56938')
