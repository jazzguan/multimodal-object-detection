"""Compile a standalone audit without constructing a release artifact."""
from hashlib import sha256
from cp20_qrerank import OUT, MODELS, read_json, context, pickle, json, np, COMMON, CROSS, LAM

def fmt(x):
    return '—' if x is None else f'{100*x:.3f}'


def effect(row,k='map50_95'):
    a,b=row['ci'][k]
    return f"{100*row['delta'][k]:+.3f} [{100*a:+.3f}, {100*b:+.3f}]"


def main():
    d=read_json(OUT/'metrics.json')
    locks={k:read_json(OUT/(k+'-lock.json')) for k in ('400','44','46')}
    audit=read_json(OUT/'test.json')
    sets=read_json(OUT/'sets.json')
    folds,scenes,_,_,clean=context()
    gates={}
    for m in MODELS:
        r=d['400'][m]
        delta=r['delta']
        gates[m]=dict(gain=delta['map50_95']>=.004,ci=r['ci']['map50_95'][0]>0,
                      folds=min(r['fold_delta'])>0,small=delta['small_ap75']>=0,light=delta['light_ap']>=0,
                      pure_transfer=all(d[k][m]['delta']['map50_95']>0 for k in ('53','25')),
                      historical=all(d[k][m]['delta'][f]>0 for k in ('77','29') for f in ('map50_95','noC7')),
                      gain29=d['29'][m]['delta']['map50_95']>=.002,test=audit[m]['passed'])
    assert not any(all(g.values()) for g in gates.values())
    stats={}
    for tag,names in [('400',clean),('77',sets['53'])]:
        with (OUT/(tag+'.pkl')).open('rb') as fp:
            _,meta,_=pickle.load(fp)
        values=[det[5] for n in names for _,det,*_ in meta[n] if det]
        stats[str(len(names))]=np.percentile(values,[50,90,99]).tolist()
    excluded=sorted(set(sets['29'])-set(sets['25']))
    text=['# CP21b 冻结簇多阈值质量重排',
          '**保留 #47。没有模型通过全部门禁，未生成候选包。** M2 两路总体收益最高，但仅 3/5 折为正，小目标 AP75 下降。M3 在两个纯净子集上为正，两路收益接近零。所有模型的 Test1000 q99 比均低于 1.42。',
          '## 数据与冻结校验',
          '基准提交 3e25e97。一次性按固定权重回放，独立追踪与原 DLL 对每个输出的类别、坐标、分数和掩码逐项相等，max_abs_diff = 0。#44 另核对旧 raw 缓存，Test1000 逐文件核对 #47。四组锁定验证 AP50、AP75、mAP、small AP75 与 1V 逐项相等。后续只改置信度，冻结每图原有至多 100 个簇。29 图直接取 77 图缓存子集。',
          '两路及两组 VLM 沿用 Fold 0 的 400 图 / 310 场景。77 图和 29 图属于同一批数据，故三路模型训练与选参均剔除 77 图所在全部场景，只使用 277 图。历史上游 CP14 与 CP9 配方固定，场景隔离针对新增重排器。按 TM 1600 个训练 ID 映射 scene_group 后，剩余 53 图 / 52 场景和 25 图 / 24 场景。历史 29 中排除 '+', '.join(excluded)+'。两个纯净集合均无 ball GT，因此 noC7 等于全量。',
          '## 训练与统计',
          '每图按基线顺序在 0.50–0.95 十个阈值分别贪心匹配，取命中均值 Q。训练折内等序回归估计 E[Q | log(S+1e-6)]，对残差建模。标准化仅拟合训练折。外层 5 折，内层在余下 4 折逐折留出，合并内层 OOF 以 mAP 选参。277 图独立按原 5 折选参后全量拟合。Test1000 只用 400 图五折锁定后全量拟合的模型。',
          'M1 全特征 Ridge，M2 深度 2 的 HistGradientBoosting，80 轮、叶子至少 40 样本、L2=10，M3 预先固定五维 Ridge。α 为 10、100、1000，λ 为 0.25、0.5、1、2、3、4。log 分数增加 λ × clip(预测残差, ±0.5)，统一减去常数避免越界，外折拼接共用相同常数。评测按新排序重新匹配。按场景配对重采样 1000 次，种子 20，区间为固定预测下差值的 2.5 和 97.5 分位数，不包含重训方差。',
          '所有类别共享参数。VLM 支持率分母为对应尺度池激活来源数，pair 优先使用 CP21b highres 与 mirror，簇无 CP21b 时使用 CP21a。边界、中心及 log 宽高比用中位绝对偏差。检测器取校准后分数最大成员。邻居按同图同类 IoU ∈ [0.15,0.70) 定义，ratio 为自身分数除以自身与最强邻居分数之和。纯 VLM 去除全部跨范式特征。',
          '## 指标与配对区间',
          '绝对指标为百分数，Δ 和方括号内 95% CI 为百分点。每行与同组基线比较。']
    for tag,table in d.items():
        text.extend([f"### {tag} · {table['base']['images']} 图 / {table['base']['scenes']} 场景",
            '|模型|mAP|Δ mAP [95% CI]|AP75|small75|sign75|light AP|noTri|noC7|Δ noC7 [95% CI]|',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
        for m,r in table.items():
            v=r['metrics']
            text.append('|'+ '|'.join([m,fmt(v['map50_95']),effect(r) if m!='base' else '—',
                         *[fmt(v[k]) for k in ('map75','small_ap75','sign_ap75','light_ap','noTri','noC7')],
                         effect(r,'noC7') if m!='base' else '—'])+'|')
        if tag in locks:
            text.append('')
            for m in MODELS:
                text.append('- '+m+' 外折 Δ 为 '+', '.join(f'{100*x:+.3f}' for x in table[m]['fold_delta'])+'。')
    text.extend(['## 参数与特征解释','M1/M3 为每标准差的残差系数。M2 为训练集单列打乱后的残差 MSE 增量，仅作描述。以下列出绝对值前五项。各折网格和全特征明细见 JSON。'])
    for tag,lock in locks.items():
        for arm,imp in lock['importance'].items():
            text.append('### '+tag+' · '+('277 图迁移' if arm=='clean' else '400 图锁定'))
            for m,w in imp.items():
                _,alpha,lam=lock['choices'][arm][m]
                text.append(f"- {m} α={alpha or '固定'}，λ={lam:g}，"+'，'.join(f'{k} {v:+.6f}' for k,v in sorted(w.items(),key=lambda t:-abs(t[1]))[:5]))
    text.extend(['## 迁移失败分析',
        '277 图与 53 图检测器命中簇的分数中位数及 P90、P99 分别为 '+' 与 '.join('/'.join(f'{x:.4f}' for x in v) for v in stats.values())+'。三路新增 TM 后，检测器最大分的分布改变。M1、M2 最依赖 VLM 与检测器分数，三路均下降。M3 不使用两路单独置信度，跨集方向更稳定，但所有纯净迁移区间均覆盖零。分布变化是可能原因，尚不能作因果归因。',
        '## Test1000 门禁',
        '只在内存压缩并重新解析，未写候选 ZIP。沿用历史 rank_gates 的支持定义，以预归档六位小数 VLM 输入核对原门禁，#47 的 V/D、q99 比、D>Vm 和闯入计数均复现。稀有类以图名及冻结簇序号一对一比对 #47，新增成员用真实末级掩码判定来源。',
        '|模型|MiB|V/D|q99 比|D>Vm %|Top-K %|五类新增单源|','|---|---:|---:|---:|---:|---:|---:|'])
    for m,r in audit.items():
        text.append(f"|{m}|{r['zip_mib']:.5f}|{r['vd']:.3f}|{r['q99']:.4f}|{fmt(r['d_gt_vm'])}|{fmt(r['intrusion'])}|{len(r['singles'])}|")
    text.append('## 未通过项')
    for m,g in gates.items():
        text.append('- '+m+' '+', '.join(k for k,v in g.items() if not v))
    text.append('## 复现')
    text.append('保留现有冻结缓存，依次运行 cp20_qrerank.py、cp20_qeval.py、cp20_qaudit.py、cp20_qreport.py。cp20_qfreeze.py 仅供初次生成缓存。')
    report=dict(metrics=d,locks=locks,test=audit,gates=gates,sets=sets,excluded29=excluded,clean=clean,
                features=COMMON+CROSS,lambda_grid=LAM,folds=folds,scenes=scenes,det_quantiles=stats,
                cache_sha256={k:sha256((OUT/(k+'.pkl')).read_bytes()).hexdigest() for k in ('44','46','400','77','test')},
                max_abs_diff=0,bootstrap=dict(draws=1000,seed=20),package=None,notes=text)
    (OUT/'report.json').write_text(json.dumps(report,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf8')
    (OUT/'report.md').write_text('\n\n'.join(text).replace('|\n\n|','|\n|')+'\n',encoding='utf8')


if __name__=='__main__':
    main()
