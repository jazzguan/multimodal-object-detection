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
    if name.startswith('cp67-wevis'):
        status={'train':'训练中','validate':'验证中','saved':'已保存','done':'已完成','stopped':'已早停'}[cur['phase']]
        if age>180 and cur['phase'] not in ('done','stopped'):status='请检查训练进程'
        print(f"CP67 | {status} | 第 {cur['epoch']}/{cfg['epochs']} 轮，第 {cur['update']}/{cur['total']} 步，四路合计每秒处理 {cur['ips']:.1f} 组，峰值显存 {cur['peak_mib']} MiB，{age} 秒前更新")
        history=[read(f'metrics{i}.json') for i in range(1,cfg['epochs']+1) if (d/f'metrics{i}.json').is_file()]
        if not history:
            print('等待首轮 400 图验证。');return
        print('最近完整轮次',history[-1]['epoch'],'| 各路 mAP / 最优轮次与 mAP / 前十框额外覆盖 @50、75、90、95（允许一框覆盖多个目标）')
        for k in history[-1]['results']:
            best=max(history,key=lambda row:row['results'][k]['map50_95']);m=history[-1]['results'][k]
            print(f"{k:6} {m['map50_95']:.5f} / 第 {best['epoch']} 轮 {best['results'][k]['map50_95']:.5f} / {m['new_top10']}")
        if status in ('训练中','验证中','已保存'):
            avg=sum(h['seconds'] for h in history[-3:])/min(3,len(history))
            print(f"按完整预算预计剩余 {max(0,(cfg['epochs']-len(history))*avg-(cur['seconds'] if len(history)<cur['epoch'] else 0))/60:.1f} 分钟")
        e=history[-1]['epoch']
        if (d/f'audit{e}.json').is_file():
            result=read(f'audit{e}.json')
            for key in ('two400','three53'):
                z=result[key];extra=z['variants']['add']
                print(f"{key} 四路合计额外覆盖 {z['any']}，补框后 mAP Δ {extra['delta']['ap']:+.6f}，一对一净变化 {extra['delta']['hits']}")
        if (d/f'location{e}.json').is_file():
            result=read(f'location{e}.json')
            for key in ('two400','three53'):
                z=result[key]['all']
                print(f"{key} 四路修框 {z['result']['ap']:.6f}，相比 CP55 {z['delta']['ap']:+.6f}，相比无新模型对照 {z['increment']['ap']:+.6f}")
        return
    if name.startswith('cp65-kd'):
        status={'training':'训练中','validating':'验证中','saved':'已保存','done':'已完成'}[cur['phase']]
        if age>180 and cur['phase']!='done':status='请检查训练进程'
        print(f"{name} | {status} | 第 {cur['epoch']}/{cfg['epochs']} 轮，第 {cur['update']}/{cur['total']} 步，{cur['ips']:.2f} 图/秒，峰值显存 {cur['peak_mib']} MiB，{age} 秒前更新")
        print(f"本轮已采纳教师目标 {cur['valid']}，其中位置更准并参与框蒸馏 {cur['better']}，平均蒸馏损失 {cur['kd']:.5f}")
        base=read('baseline.json')
        print(f"原 H2 单模 {base['map50_95']:.5f}；原 H2 加入 CP55 后，两路 {base['combined']['two400-cp55']['ap']:.5f}，三路 {base['combined']['three53-cp55']['ap']:.5f}")
        history=[read(f'metrics{i}.json') for i in range(1,cfg['epochs']+1) if (d/f'metrics{i}.json').is_file()]
        if not history:print('尚无完整验证结果。')
        for item in history:
            a,b=[item['results'][k] for k in ('control','student')];delta=item['delta']
            print(f"第 {item['epoch']} 轮 普通微调 {a['map50_95']:.5f}，蒸馏 {b['map50_95']:.5f}，差 {delta['map50_95']:+.5f}")
            for tag in ['two400','three53']:
                key=tag+'-cp55';v=b['combined'][key];h=base['combined'][key]
                print(f"  {tag} 加入 CP55：{v['ap']:.5f}，相比普通微调 {delta[tag]['ap']:+.5f}，相比原 H2 {v['ap']-h['ap']:+.5f}，共同八类相比原 H2 {v['common']-h['common']:+.5f}")
        if status in ('训练中','验证中'):
            seconds=sum(r['time'] for r in history)/len(history) if history else cur['total']*cfg['batch']/cur['ips']+20
            left=(cfg['epochs']-len(history))*seconds-(cur['seconds'] if len(history)<cur['epoch'] else 0)
            print(f"预计还需 {max(0,left)/60:.1f} 分钟。")
        return
    if name.startswith('cp64-dual'):
        phase=cur['phase'];status={'training':'训练中','validating':'验证中','saved':'已保存','done':'已完成','stopped':'已早停'}[phase]
        if age>180 and phase not in ('stopped','done'):status='状态更新超时，请检查进程'
        print(f"{name} | {status} | 状态更新于 {age} 秒前")
        print(f"第 {cur['epoch']}/{cfg['epochs']} 轮，第 {cur['update']}/{cur['total']} 步，{cur['ips']:.2f} 图/秒，峰值显存 {cur['peak_mib']} MiB")
        if cur.get('reason'):print('早停原因：',cur['reason'])
        vals=[read(f'metrics{i}.json') for i in range(1,cfg['epochs']+1) if (d/f'metrics{i}.json').is_file()]
        if not vals:print('暂无完整验证结果。');return
        if vals and phase in ('training','validating','saved') and age<=180:
            typical=sum(v['time'] for v in vals)/len(vals)
            left=(cfg['epochs']-len(vals))*typical
            if cur['epoch']>len(vals):left-=cur['seconds']+(age if phase=='validating' else 0)
            print(f"按已完成轮次均值 {typical:.0f} 秒估算，跑满还需约 {max(0,left)/60:.0f} 分钟；触发早停会提前结束。")
        recent=vals[-1];best=max(vals,key=lambda v:v['map50_95'])
        print(f"第 {recent['epoch']} 轮：单模 {recent['map50_95']:.5f}，AP50 {recent['map50']:.5f}，AP75 {recent['map75']:.5f}；最佳第 {best['epoch']} 轮 {best['map50_95']:.5f}")
        for key in ('two400-cp55','three53-cp55'):
            v=recent['combined'][key]
            print(f"{key} 固定融合 {v['ap']:.5f}，增量 {v['delta']:+.5f}，共同 8 类 {v['common']:+.5f}，净覆盖 @50/75/90/95 {v['net']}")
        check=next((v for v in reversed(vals) if 'sensor_delta' in v),None)
        if check:print(f"第 {check['epoch']} 轮移除传感器支路后 {check['rgb_only']:.5f}，开启支路的变化 {check['sensor_delta']:+.5f}")
        if (d/'paired.json').exists():
            paired=read('paired.json')['epochs']
            if paired:
                ep=max(paired,key=int);row=paired[ep]
                print(f"第 {ep} 轮，在 #47 上用新模型替换单视图 H2 的增量：400 图 {row['two400']['vs_h2']['ap']:+.5f}，53 图 {row['three53']['vs_h2']['ap']:+.5f}")
                print(f"加入 CP55 后一一匹配净变化 @50/75/90/95：400 图 {row['two400']['vs_cp55']['hits']}，53 图 {row['three53']['vs_cp55']['hits']}")
        return
    if name.startswith('cp63-pair'):
        phase={'train':'训练中','validate':'验证中','done':'已完成','early stop':'已早停','saved':'已保存'}.get(cur['phase'],cur['phase'])
        print(f"{name} | {phase} | 第 {cur['epoch']}/{cfg['epochs']} 轮，{cur['batch']}/{cur['batches']} 批，{cur['ips']:.1f} 图/秒（每路），峰值显存 {cur['peak']} MiB，{age} 秒前更新")
        if age>180 and cur['phase'] not in ('done','early stop'):print('请检查进程是否在运行')
        history=[read(f'metrics{i}.json') for i in range(1,cfg['epochs']+1) if (d/f'metrics{i}.json').exists()]
        if not history:print('还没有完整验证结果。');return
        for key,label in [('conv','ConvNeXt-L'),('swin','Swin-T')]:
            best=max(history,key=lambda r:r['results'][key]['map50_95']);m=history[-1]['results'][key]
            two,three=[m['combined'][tag+'-cp55'] for tag in ('two400','three53')]
            print(f"{label} 第 {history[-1]['epoch']} 轮：单模 {m['map50_95']:.5f}，AP75 {m['map75']:.5f}，最佳第 {best['epoch']} 轮 {best['results'][key]['map50_95']:.5f}")
            print(f"  CP55 固定融合增量 400 图 {two['delta']:+.5f} / 三路 53 图 {three['delta']:+.5f}；400 图新增覆盖 @50/75/90/95 {two['extra']}")
        return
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
    names=['cp67-wevis-f0-v1','cp65-kd-f0-v1','cp64-dual-f0-v1','cp63-pair-f0-v1','cp52-native-f0-v1','cp52-native','cp51/wevis-h2-f0-v1','cp32-ground-v1','cp30-h2l-w1152-tri-f0-v3']
    active=next((k for k in names if (ROOT/k/'state.json').exists() or (ROOT/k/'cache_state.json').exists()),None)
    p=argparse.ArgumentParser();p.add_argument('--name',default=active);report(p.parse_args().name)
