"""Course notebook and matching prediction archive for each independent CP55 extension."""
import sys,argparse
from cp22_data import ROOT,WV,BUILD,sha,dump
from cp45_panels import read
from cp66_infer import freeze,NAMES,CONTROL,RUN
from package_cp55 import OLD,RANK_PATH,D as PRIOR
from review_cp25 import build_review
from replay_cp55 import build,deliver
from replay_cp66 import combine
from verify_review import check


def package(kind):
    d=freeze(kind);cfg=read(d/'decision.json')
    prior=build(PRIOR/'reference/47/results.zip',OLD,RANK_PATH,WV/'release')
    q=combine(prior,d);tmp=d/'results.tmp';h=deliver(q,tmp)
    sys.path.insert(0,str(ROOT));from competition import verify_archive
    result=d/'results.zip'
    if result.exists():assert sha(result)==sha(tmp)
    tmp.replace(result);verify_archive(result)
    m=dict(**cfg,detector=sha(d/'detector.json.gz'),submission_txt=h,result_sha=sha(result),images=len(q),boxes=sum(map(len,q.values())))
    dump(d/'manifest.json',m)
    files={'wevis/cp36/'+k:OLD/k for k in ['manifest.json','decision.json','detector.json.gz','edges.npz']}
    files.update({'wevis/cp66/'+k:d/k for k in ['manifest.json','decision.json','detector.json.gz']})
    files['wevis/cp66/validation.json']=CONTROL/'metrics2.json' if kind=='kd' else RUN/'comparison.json'
    for report in ['cp30-37','cp52-56','cp65']:files[f'wevis/reports/{report}.md']=WV/f'reports/{report}.md'
    files['competition.py']=ROOT/'competition.py'
    if kind=='kd':
        detail='''采用 H2 第 19 轮的 EMA 作为 1408×832 教师，根据人工标注逐目标匹配。对可靠目标蒸馏特征和类别，对教师定位更准的框额外监督几何误差。学生用 1152×704 整图更新解码器，使用第 2 轮 EMA。400 图单模 mAP50–95 为 0.527415，加入 CP55 后两路 400 图为 0.579422，三路 53 图为 0.597290。与同轮普通微调组合相比，一组略降、一组略升。'''
        steps='cp65_teacher.py, train_cp65.py, cp66_infer.py kd'
    else:
        a=read(RUN/'comparison.json');two,three=[a[t]['metrics']['native']['ap'] for t in ['two400','three53']]
        detail=f'''从 H2 第 19 轮 EMA 初始化，针对 1080p 图像，从原图按目标尺度加权抽样 1152×704 窗口，裁剪三模态和标签，训练解码器 3 轮。验证和推理取四角重叠窗口，过滤内部截断和面积大于 96² 像素的检测框，回投到原图后同类去重。低分辨率图沿用原组合。融合后两路 400 图 mAP50–95 为 {two:.6f}，三路 53 图为 {three:.6f}。'''
        steps='cp65_teacher.py, train_cp65.py, train_cp66.py, cp66_tiles.py, cp66_infer.py native'
    summary=f'''# 多模态目标检测 · {d.name}

团队：张汇智（WeVis、CP18a、基础融合），管锦泽（TM、H2 训练、多模态融合及本次实验）。

**基础方案**：以队内 #47 为基础，融合 RGB、红外和深度的检测证据，经多视图 H2 和局部边界复核，在稳定类别上转移坐标和置信度，得到 CP55。新增分支使用 Train2000 训练折 1600 图，去除重复标签并裁入图像，几何变换同步，随机丢弃传感器并扰动亮度以应对噪声。

**增量方法**：{detail}

**评估与输出**：验证子集重叠，曾用于选型。冻结模型后在测试图上推理，同类别匹配后以固定系数更新位置和分数，限制未匹配框的置信度。每图最多 100 框，共 1000 份 TXT。'''
    run=f'''# {d.name}
CPU: run python wevis/src/replay_cp66.py from this directory (NumPy, Pillow). Rebuild #47 and CP55 from detector banks and features; verify merged TXT digests.
GPU: follow wevis/reports/cp30-37.md and cp52-56.md for the CP55 inputs, then wevis/reports/cp65.md. From wevis/src run these Python scripts in order: {steps}. Only run final inference on Test1000 after freezing. Weights are not embedded. See wevis/cp66/decision.json and validation.json for settings and Fold 0 metrics.'''
    build_review(d.name,files,summary,'replay_cp66.py',run)
    check(d.name)

if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('kind',choices=NAMES);package(cli.parse_args().kind)
