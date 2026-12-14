"""Build a versioned result and the matching course notebook from two frozen methods."""
import json,sys
from pathlib import Path
from zipfile import ZipFile
from cp22_data import ROOT,WV,BUILD,SPLIT,sha,dump
from review_cp25 import build_review,RANK_PATH
from replay_cp55 import build,deliver,ROUTE,parse
NAME='CP55-Route-57110'
OLD=BUILD/'CP37-E10-T5-58141';D=BUILD/NAME


def package():
    a=BUILD/'cp55/audit.json';audit=json.loads(a.read_text());assert audit['split']==sha(SPLIT)
    assert audit['route']==ROUTE and audit['implementation']==sha(WV/'src/cp55_route.py')
    assert all(d[k]['bootstrap']['bounds'][0]>0 for d in audit['runs'].values() for k in ['fixed','crossfit'])
    D.mkdir(exist_ok=True);decision=dict(name=NAME,route=ROUTE,audit_sha=sha(a),cp37_sha=sha(OLD/'manifest.json'),code=audit['implementation'])
    if (D/'decision.json').is_file():assert decision==json.loads((D/'decision.json').read_text())
    else:dump(D/'decision.json',decision)
    from replay_release import replay
    replay(D/'reference')
    base=D/'reference/47/results.zip';q=build(base,OLD,RANK_PATH,WV/'release');tmp=D/'result.tmp';h=deliver(q,tmp)
    sys.path.insert(0,str(ROOT));from competition import verify_archive
    out=D/'results.zip'
    if out.is_file():assert sha(out)==sha(tmp)
    tmp.replace(out);verify_archive(out)
    with ZipFile(out) as z,ZipFile(base) as origin:
        p=parse(z);b=parse(origin);assert sorted(z.namelist())==sorted(origin.namelist()) and len(p)==1000
        assert all(len(p[n])==len(b[n])<=100 for n in p)
        for n in b:
            keep=lambda r:sorted(tuple(x) for x in r if int(x[0]) not in ROUTE['coordinate'])
            assert keep(b[n])==keep(p[n]),n
    m=dict(**decision,submission_txt=h,result_sha=sha(out),images=len(q),boxes=sum(map(len,q.values())),bytes=out.stat().st_size)
    dump(D/'manifest.json',m);print(m,flush=True);return m


def review(m):
    files={'wevis/cp36/'+k:OLD/k for k in ['manifest.json','decision.json','detector.json.gz','edges.npz']}
    files.update({'wevis/cp55/'+k:D/k for k in ['manifest.json','decision.json']});files['wevis/cp55/audit.json']=BUILD/'cp55/audit.json'
    files['competition.py']=ROOT/'competition.py';files['wevis/reports/cp30-37.md']=WV/'reports/cp30-37.md'
    summary=f'''# 三模态目标检测 · {NAME}

团队：张汇智（WeVis 多视图、CP18a、基础融合），管锦泽（TM、三模态 H2-DETR、边界复核与分类别融合）。

**方法。** 从队内三路检测器 #47 出发，运行独立 H2-DETR-L 的原尺度、放大、镜像和切片检测，并以多模态局部边界网络复核。两套输出按同类 IoU 至少 0.60 一对一匹配。对人、动物、标志、自行车和汽车移入已配对的四路定位与置信度；灯类只更新定位。保留原始候选集合及其他类别，降低新模型不稳定时引入高分误检的风险。

**训练和噪声。** H2 使用公开预训练权重及 Train2000 中按场景划分的 1,600 张训练图。RGB 和红外、深度、深度有效性掩码分别编码，再用三个尺度的门控残差融合。各模态共享几何增强，单独做光度扰动和传感器失活。训练标注裁入图像并去重；定位时按独立模型的逐边方向一致性及不确定度限制更新。测试集只对已冻结的方法执行推理。

**验证。** 400 图不含 TM，mAP50–95 由 0.564221 到 0.571102；其中排除 TM 训练场景的 53 图加入 TM，由 0.586183 到 0.596289。按场景分五折、每折在另外四折重选更新类别，合并结果分别为 0.570340、0.593521。两组有重叠，曾用于开发和选型，不能代替正式成绩。

**输出。** {m['images']} 个同名 TXT，共 {m['boxes']} 个框，每图至多 100 个。'''
    run='''# CP55: reproducible routing

CPU (Python 3.10+, NumPy and Pillow): run `python wevis/src/replay_cp55.py` from the unpacked directory. It rebuilds the original releases from the prediction banks, constructs the H2 voting ensemble using cached detector and boundary evidence, then associates and transfers the approved rows. The TXT hash must match wevis/cp55/manifest.json. Intermediate ZIP files are generated locally. The archive contains no raw competition images or pretrained weights.

For retraining and GPU inference see wevis/README.md, wevis/cp24/RUN.md and wevis/reports/cp30-37.md. Train H2, produce the five views and run CP36 packaging with the e10 configuration in wevis/cp36/manifest.json. Repeat validation views at e19. The validation comparisons use the output of cp45_panels.py for cp37 and strong only; other experiments are not part of test inference. Read wevis/cp55/audit.json for per-class AP, matching stress tests, cross-fit selections and bootstrap. Run cp55_eval.py before package_cp55.py. Route eligibility requires 80 and 12 labels in the two diagnostics and positive location-only AP changes in both. Transfer confidence only if the rank-only change is also positive in both. Selection uses training annotations only. The two controls overlap. Grouped cross-fitting assesses the selection rule, not all preceding model selection steps. A GPU retrain may vary; the replay is deterministic for these archived model outputs.
'''
    build_review(NAME,files,summary,'replay_cp55.py',run)

if __name__=='__main__':review(package())
