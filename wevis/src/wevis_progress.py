"""Read-only one-shot training and validation progress. Requires Python 3.10+."""
import argparse,json,time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]/'build/cp22'




def validation(d,epoch):
    folder=d/'decode'/f'e{epoch}'
    load=lambda p:json.loads(p.read_text(encoding='utf8'))
    decision=d/'decision.json'
    if decision.is_file():
        r=load(decision)
        print('生成评估：',r['status'])
    for k in ['probe-32-val-r-mass','val-r-mass','val-n-mass','val-f-mass']:
        result=folder/(k+'.evaluation.json');progress=folder/(k+'.json')
        if result.is_file():
            v=load(result);m=v['mass'];b=v['prior']
            print(f"{k} | {m['images']} 图，单视图 mAP {m['map50_95']:.5f}，原组合 {b['map50_95']:.5f}，新增覆盖@50/75/90 {m['gain']}")
        elif progress.is_file():
            print(f"正在解码 {k}：{len(load(progress)['records'])}/{32 if k.startswith('probe') else 400} 图")
    for name in ['r','rnf']:
        file=folder/('cp62-'+name+'.json')
        if not file.is_file():continue
        m=load(file)['controls']
        for tag in ('two400-cp55','three53-cp55'):
            if tag not in m:continue
            pack=m[tag];a=pack['joint']
            print(f"本地 {name} {tag}：{pack['base']['ap']:.5f} → {a['ap']:.5f}，增量 {a['delta']['ap']:+.5f}，共同 8 类 {a['delta']['common']:+.5f}")

def report(name):
    d=ROOT/name
    read=lambda s:json.loads((d/s).read_text(encoding='utf8'))
    if name=='cp52-native':
        tr=set(Path(r).stem for r in (ROOT.parents[1]/'fold0/train1600.txt').read_text(encoding='utf8').splitlines())
        active=[]
        for view in ['normal','mirror']:
            files={f.stem for f in (d/'train'/view).glob('*.pt')};active.append(len(files))
            print(f'{view} 训练 {len(files&tr)}/1600，验证 {len(files-tr)}/400')
        print(f'特征缓存共 {sum(active)}/4000；此阶段尚无新检测分数')
        return
    cfg=read('config.json');cur=read('state.json')
    age=round(time.time()-(d/'state.json').stat().st_mtime)
    if 'example' in cur:
        step,seen,total=cur['step'],cur['example'],cur['total']
        speed=cur.get('ips') or seen/max(cur['seconds'],.001)
        remain=((cfg['epochs']-cur['epoch'])*total+total-seen)/speed
        last=[j for j in range(1,cfg['epochs']+1) if (d/f'e{j}.pt').is_file()]
        done=len(last)==cfg['epochs'] and (not cfg.get('diag',0) or (d/f"loss{cfg['epochs']}.json").is_file())
        status='已跑完' if done else '请检查进程' if age>180 else '近期有更新'
        print(f"{name} | {status} | 状态文件更新于 {age} 秒前")
        print(f"训练 {cur['epoch']}/{cfg['epochs']} 轮，本轮 {seen}/{total} 图，累计 {step} 步，{speed:.2f} 图/秒，峰值显存 {cur['peak']} MiB")
        print(f"训练损失 {cur.get('language',cur.get('loss')):.4f}，坐标损失 {cur['coord']:.4f}，梯度范数 {cur['grad']:.4f}（非检测分数）")
        if not done and age<=180 and seen>=80:print(f"按本轮平均速度估计，剩余训练约 {remain/60:.0f} 分钟，未含验证")
        if last:print('已保存权重：',', '.join(f'e{j}.pt' for j in last))
        if done and name.startswith('cp52-'):validation(d,cfg['epochs'])
        for j in last:
            if (d/f'loss{j}.json').is_file():
                loss=read(f'loss{j}.json')
                print(f'第 {j} 轮验证答案损失 {loss[0]:.4f}，坐标损失 {loss[1]:.4f}（非检测分数）')
        return
    if 'batches' in cur:
        cur.update(update=cur['batch'],total=cur['batches'],peak_mib=cur['peak'])
    vals=[read(f'metrics{i}.json') for i in range(1,cfg['epochs']+1) if (d/f'metrics{i}.json').is_file()]
    status='已跑完' if len(vals)==cfg['epochs'] else '请检查进程' if age>180 else '近期有更新'
    print(f"{name} | {status} | 状态文件更新于 {age} 秒前")
    print(f"训练 {cur['epoch']}/{cfg['epochs']} 轮，本轮 {cur['update']}/{cur['total']} 步，{cur['ips']:.2f} 图/秒，峰值显存 {cur['peak_mib']} MiB")
    if vals:
        for label,val in [('最近',vals[-1]),('最佳',max(vals,key=lambda r:r['map50_95']))]:
            print(f"{label}：第 {val['epoch']} 轮，单模 mAP {val['map50_95']:.5f}，AP50 {val['map50']:.5f}，AP75 {val['map75']:.5f}")
    for i in reversed(range(1,cfg['epochs']+1)):
        f=f'cp36-val{i}-0.85.json'
        if not (d/f).exists():continue
        r=read(f)['tests'].get('location',{})
        if not all(t in r for t in ('two400','three53')):continue
        print(f"固定融合：第 {i} 轮，400 图 {r['two400']['mAP']:.5f}，53 图 {r['three53']['mAP']:.5f}（本地验证）")
        break


if __name__=='__main__':
    names=['cp52-native-f0-v1','cp52-native','cp51/wevis-h2-f0-v1','cp32-ground-v1','cp30-h2l-w1152-tri-f0-v3']
    active=next((k for k in names if (ROOT/k/'state.json').exists() or (ROOT/k/'cache_state.json').exists()),None)
    p=argparse.ArgumentParser();p.add_argument('--name',default=active);report(p.parse_args().name)
