"""Course artifact and independent reconstruction for the registered detector."""
from zipfile import ZipFile
import sys,json,gzip
from cp44_freeze import DEST,BUILD,NAME,WV,ROOT,read,dump,sha,freeze
from replay_cp44 import materialize,deliver,parse
from review_cp25 import build_review


def package():
    cfg=freeze();info=read(DEST/'inference.json');blob=DEST/'specialists.json.gz'
    assert info['identity']==sha(DEST/'decision.json')+sha(WV/'src/cp44_infer.py')
    assert sha(blob)==info['sha'] and info['images']==1000
    detections=json.loads(gzip.decompress(blob.read_bytes()))
    registered=sum(bool(row['evidence']) for row in detections.values())
    if not registered:raise RuntimeError('Empty registration branch: check feature parity')
    print('Scene registration active:',registered,'images',flush=True)
    manifest=dict(cfg,evidence=info['sha'],inference=info['identity'])
    q=materialize(BUILD.parent/'47/results.zip',DEST,manifest);out=DEST/'results.zip';tmp=DEST/'candidate.tmp'
    digest=deliver(q,tmp)
    if out.is_file() and sha(tmp)!=sha(out):raise RuntimeError('Candidate changed')
    tmp.replace(out);sys.path.insert(0,str(ROOT));from competition import verify_archive
    verify_archive(out)
    with ZipFile(out) as z:
        p=parse(z);assert len(p)==1000 and all(len(p[n])==len(q[n])<=100 for n in p)
    manifest.update(images=len(q),boxes=sum(map(len,q.values())),result_sha=sha(out),submission_txt=digest,bytes=out.stat().st_size)
    dump(DEST/'manifest.json',manifest)
    print('Packaged',NAME,manifest['boxes'],digest,flush=True)
    return manifest


def review(m):
    extra={'wevis/cp44/'+n:DEST/n for n in ['decision.json','manifest.json','specialists.json.gz']}
    extra['competition.py']=ROOT/'competition.py';v=m['validation']
    method=f'''# 三模态目标检测 · {NAME}

队内分工：张汇智（WeVis 多视图、CP18a 和基础融合），管锦泽（TM、场景匹配、无人机定位网络和融合）。

**思路。** 从原三路检测器 #47 出发。可见光、红外和深度图经预训练 WeVisOne 的视觉编码器提取多层特征，按图像内容从训练库中检索相似场景。先以 SIFT 对应与鲁棒变换估计视角，再以局部目标模板核对。只有场景、外观和位置共同支持时才提升标志和灯类分数，灯类另做位置融合与补漏。针对低分辨率无人机，利用训练图的对齐背景中值和残差，在候选区域运行小型卷积网络，保留原预测一半权重。新分支不使用文件名推断类别或位置。

**噪声处理。** 训练框裁入边界、去重。多参考图的稳健投票降低单个错误标签的影响。三模态残差使用中位绝对偏差归一化，局部网络对输入作强度扰动和随机残差失活，学习带扰动框的边界修正。参考库与网络均来自 Train2000 的 1,600 张训练图。Test1000 仅运行已定配置的推理。

**本地验证。** 400 张图使用 VLM 与单折 CP18a，mAP50–95 从 {v['two400']['old']['map50_95']:.6f} 到 {v['two400']['new']['map50_95']:.6f}；排除 TM 训练场景的 53 张三路子集从 {v['three53']['old']['map50_95']:.6f} 到 {v['three53']['new']['map50_95']:.6f}。后者不含低分辨率无人机。两组重叠，均用于选模，不能等同正式成绩。

**结果。** 1,000 个同名 TXT，共 {m['boxes']} 个框，按类别、归一化中心点和宽高、置信度输出，每张最多 100 个框。'''
    run='''# CP44

Exact CPU replay: from this extracted directory run `python wevis/src/replay_cp44.py` with NumPy and Pillow. The replay builds #47 from the original 22 prediction banks. It aggregates the image registration hypotheses and applies the CNN predictions cached in `wevis/cp44/specialists.json.gz`. This file is evidence for each image, not a copy of results.zip. SHA256 checks cover the data, baseline and final TXT files.

To retrain with the competition data and GPU, see wevis/README.md for the original detector bank and its dependencies. Use the external WeVisOne-VL-2B snapshot pinned in fetch_cp32.py. The new branch uses only its frozen visual features. Training uses Python 3.10, NumPy, Pillow, OpenCV, torch, torchvision and transformers 5.5.3. The audit also needs scikit-learn, threadpoolctl and the DINOv3 weights described in cp23_verifier.py. From wevis/src, with data and weights installed at the repository root. The following commands include CP29 and CP24 only to reproduce the validation comparisons. The final CP44 predictions do not depend on these two audit models:

    python replay_release.py
    python cp22_data.py
    python cp22_eval.py --vlm ../fold0/vlm_cp21b_cp9_val400.json --calibrated --detector ../fold0/cp18a_val400_xc.json --suppressed
    python train_cp22.py --name boundary-precision-v2 --precision --epochs 24 --batch 96 --side 128 --seed 2201
    python train_cp23.py --name verify-dino-v1 --epochs 16 --side 192 --batch 48 --seed 2301
    python cp23_eval.py
    python cp24_rank.py
    python cp29_specialist.py --fold 0 --name cp29-tri-f0 --seed 2901
    python cp29_specialist.py --fold 1 --name cp29-tri-f1 --seed 2902
    python cp29_specialist.py --fold 2 --name cp29-tri-f2 --seed 2903
    python cp29_specialist.py --fold 3 --name cp29-tri-f3 --seed 2904
    python cp29_specialist.py --fold 4 --name cp29-tri-f4 --seed 2905
    python cp29_views.py --tag tri --step 800 1600 2400
    python cp29_compare.py --tag tri --step 800 1600 2400
    python cp32_cache.py --split fit val --flip 0
    python cp40_background.py
    python cp40_features.py
    python cp40_local.py --threads 4
    python cp40_val.py
    python cp41_index.py
    python cp43_keypoints.py
    python cp43_scene.py
    python cp43_eval.py
    python cp44_eval.py --ci
    python cp44_freeze.py
    python cp32_cache.py --split test --flip 0
    python cp44_check.py
    python cp44_infer.py
    python package_cp44.py

Retraining and feature registration can vary across platforms. Use the CPU replay for an exact check of the archived run.
'''
    build_review(NAME,extra,method,'replay_cp44.py',run,include_ranker=False)

if __name__=='__main__':review(package())
