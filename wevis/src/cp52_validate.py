"""Finite local validation tail for CP52. Never touch test images, cloud or submissions."""
from pathlib import Path
import time,subprocess,sys,json,argparse
from cp22_data import BUILD,sha,dump,SPLIT
from cp45_panels import read


def run(a):
    d=BUILD/a.name;cfg=read(d/'config.json');assert cfg['split']==sha(SPLIT) and not cfg['smoke'] and not cfg['full']
    key='e'+str(cfg['epochs']);out=d/'decode'/key;out.mkdir(parents=True,exist_ok=True)
    stamp=d/'state.json';deadline=time.time()+5*3600;target=d/(key+'.pt')
    while not target.is_file():
        if time.time()>deadline or time.time()-stamp.stat().st_mtime>480:raise RuntimeError('Training stopped advancing; check run before validation')
        time.sleep(18)
    while True:
        m=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip()
        if int(m.splitlines()[0])>5550:break
        if time.time()>deadline:raise RuntimeError('GPU occupied')
        time.sleep(10)
    script=Path(__file__).with_name('cp52_decode.py');prefix=[sys.executable,'-X','utf8','-u',str(script),'--name',a.name,'--checkpoint',key]
    def invoke(*args):subprocess.run(prefix+list(args),check=True)
    invoke('--limit','32','--views','r')
    probe=read(out/'probe-32-val-r-mass.evaluation.json');v=probe['mass'];baseline=probe['prior']
    result={'model':sha(target),'probe':v,'matched_reference':baseline}
    # A weak standalone view can still be a good independent witness for localization.
    if v['map50_95']<.34 and v['gain'][1]+v['gain'][2]<7:
        result['status']='stop: weak generation and no additional coverage';dump(d/'decision.json',result);return
    raw=read(out/'probe-32-val-r-mass.json');full=out/'val-r-mass.json'
    if not full.is_file():dump(full,raw)
    invoke('--views','r');single=read(out/'val-combined-r.metrics.json');result['one_view']=single
    print('real validation',single['solo']['map50_95'],single['two400old']['delta'],single['three53old']['delta'],flush=True)
    if single['solo']['map50_95']>=.403 or (single['two400old']['delta'][0]>0 and single['three53old']['delta'][0]>0):
        result['status']='multi-view validation';dump(d/'decision.json',result)
        invoke('--views','r','n','f');result['three_views']=read(out/'val-combined-r-n-f.metrics.json')
    result['status']='validation complete';dump(d/'decision.json',result)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',default='cp52-native-f0-v1');run(p.parse_args())
