"""Lock a class-limited reranker, then run and independently replay on CPU."""
import sys,shutil,subprocess,tempfile
from cp68 import replay,sha,Path,json,ZipFile,ZIP_DEFLATED
from cp45_panels import read,truth,BUILD,DEST,WV,evaluate
from cp22_data import dump,ROOT
from cp55_route import transfer
sys.path.insert(0,str(ROOT))
from competition import verify_archive

name='CP68-Team-Rank'
base=BUILD/'cp68'
dest=BUILD/name
review=ROOT/'work/review'/name
key='h2-joint-0.35'


def freeze():
    stats=read(base/'scores.json')
    classes=[i for i in range(12) if all(str(i) in stats[tag]['base']['per_class']
             and stats[tag]['base']['per_class'][str(i)]['gt']>=minimum
             and stats[tag][key]['per_class'][str(i)]['ap'][0]>stats[tag]['base']['per_class'][str(i)]['ap'][0]
             for tag,minimum in [('two',100),('three',15),('cp55_400',100),('cp55_53',15)])]
    assert classes==[0,2,3,5]
    g=truth()
    scores={}
    for tag,data in [('two','two400'),('three','three53'),('cp55_400','two400'),('cp55_53','three53'),('vlm',None)]:
        rows=read(BUILD/'fold0'/f'{data}.json') if data else read(WV/'fold0/vlm_cp21b_area_val400.json')
        if tag.startswith('cp55'):
            rows=transfer(rows,read(DEST/f'cp37-{data}.json'))
        new=read(base/f'{tag}-{key}.json')
        q={n:sorted([r for r in rows[n] if r[0] not in classes]+[r for r in new[n] if r[0] in classes],key=lambda r:-r[5]) for n in rows}
        assert all(len(q[n])==len(rows[n]) for n in rows)
        metrics=evaluate(q,g)
        scores[tag]={k:[float(stats[tag]['base'][k]),float(metrics[k])] for k in ('primary','alternative','ap50','ap75')}
        print(tag,scores[tag])
        assert scores[tag]['primary'][1]>scores[tag]['primary'][0]
    model=dict(model=read(base/'h2.json'),classes=classes,mode='joint',alpha=.35,use_h2=True,scores=scores)
    dest.mkdir(exist_ok=True)
    dump(dest/'frozen.json',model)
    return model


def build(model):
    p=review/'src'
    p.mkdir(parents=True,exist_ok=True)
    old=BUILD/'CP37-E10-T5-58141'
    inputs={'team.zip':ROOT/'work/candidates/team-0625/results.zip','detector.json.gz':old/'detector.json.gz','sizes.json':WV/'release/sizes.json'}
    model['inputs']={n:sha(f) for n,f in inputs.items()}
    assert model['inputs']['team.zip']=='f8bc1d82f212eb538633eebf0cf2302b34b9d9102e4f96f77ce63f02e702dc38'
    assert model['inputs']['detector.json.gz']==read(old/'manifest.json')['detector']
    verify_archive(inputs['team.zip'])
    for k,v in inputs.items():
        shutil.copyfile(v,p/k)
    dump(p/'model.json',model)
    out=dest/'results.zip'
    h=replay(p,out)
    verify_archive(out)
    (p/'txt.sha256').write_text(h)
    for file in ['cp68.py','train_cp68.py','package_cp68.py']:
        shutil.copyfile(WV/'src'/file,p/file)
    from cp20_area_package import parse
    with ZipFile(out) as a,ZipFile(inputs['team.zip']) as b:
        q=parse(a)
        team=parse(b)
    total=changed=0
    for n,rows in team.items():
        fixed=lambda rr:sorted(r for r in rr if r[0] not in model['classes'])
        assert fixed(rows)==fixed(q[n])
        before=sorted(rows)
        after=sorted(q[n])
        assert [r[:5] for r in before]==[r[:5] for r in after]
        changed+=sum(x[5]!=y[5] for x,y in zip(before,after))
        total+=len(rows)
    manifest=dict(sha256=sha(out),txt=h,boxes=total,changed=changed,bytes=out.stat().st_size)
    print(manifest)
    dump(dest/'manifest.json',manifest)
    summary=f"""# CP68 多模态检测框质量排序

张汇智、管锦泽团队。输入是队内已提交的 0.625 版本预测和 H2-DETR 三模态检测器第 10 轮的多视图预测。上游新方案仅保留结果包，本附件可从两份冻结预测重建本轮结果，无法从原始图像重训上游新方案。以本附件的代码和说明为准，历史项目版本 CP66 是另一套实验。

Train2000 的 Fold 0 预留 400 图上，使用旧两路组合产生训练候选，分场景五折评估。对同类按置信度贪心匹配，学习 IoU 0.50 命中概率及命中后十档 IoU 的平均通过率。输入包含几何、同类竞争、跨类重叠、H2 同类支持等。两头概率相乘后与原分按 0.35 和 0.65 做几何平均。仅修改人、动物、座椅、自行车的分数。类别按四组代理对照筛选，53 图评估时排除相关场景。各面板重叠且参与选型，不代表 0.625 输入的实际增益。模型只在训练集上拟合。

解压附件后在目录中运行 python cp68.py 或运行本 Notebook，依赖 Python 3.10+ 和 NumPy。程序校验输入、写出 results.zip，并验证 1000 个 TXT 的文件名与内容。共 {total} 框，改变 {changed} 个置信度。坐标和类别全部保留。模型参数和验证指标在 model.json 中。train_cp68.py 与 package_cp68.py 是团队 WeVis 工程内的开发脚本，重新训练需另备工程、Train2000 标注、Fold 0 及 H2 验证缓存。"""
    (p/'README.md').write_text(summary,encoding='utf8')
    code="from pathlib import Path\nfrom cp68 import replay\nreplay(Path.cwd(), Path('results.zip'))"
    dump(p/'main.ipynb',dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python')),cells=[dict(cell_type='markdown',id='intro',metadata={},source=summary),dict(cell_type='code',id='run',metadata={},execution_count=None,outputs=[],source=code)]))
    pkg=review/(name+'-source.zip')
    with ZipFile(pkg,'w',compression=ZIP_DEFLATED) as z:
        for k in [*inputs,'cp68.py','train_cp68.py','package_cp68.py','model.json','main.ipynb','txt.sha256','README.md']:
            z.write(p/k,k)
    with tempfile.TemporaryDirectory(dir=review) as folder:
        with ZipFile(pkg) as z:
            assert z.testzip() is None
            z.extractall(folder)
        subprocess.run([sys.executable,'cp68.py'],cwd=folder,check=True)
        assert sha(Path(folder)/'results.zip')==sha(out)
    print('Verified',pkg,sha(pkg))


if __name__=='__main__':
    build(freeze())
