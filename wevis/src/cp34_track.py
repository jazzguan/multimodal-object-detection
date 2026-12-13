"""Concurrent CPU validation stage for a finite H2 training run."""
import argparse,time,json
from cp22_data import BUILD
from cp30_check import run
from cp34_assess import evaluate,SCHEMES


def follow(a):
    root=BUILD/a.name;cfg=json.loads((root/'config.json').read_text())
    assert 0<min(a.epoch)<=max(a.epoch)<=cfg['epochs']
    for e in a.epoch:
        while not (root/f'metrics{e}.json').is_file():
            if time.time()-(root/'state.json').stat().st_mtime>900:raise RuntimeError('No recent training progress')
            time.sleep(6)
        print('stage',e,flush=True)
        if e in a.full:run(a.name,e)
        evaluate(root,[f'val{e}'],{k:SCHEMES[k] for k in ('plain','concur','concur_high','both','fine')})
    print('DONE',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',required=True)
    p.add_argument('--epoch',nargs='+',type=int,default=[7,8,10,12,14,16,18,20,22,24])
    p.add_argument('--full',nargs='+',type=int,default=[8,12,16,20,24]);follow(p.parse_args())
