"""Complete the finite CP30 run with paired validation on its saved outputs."""
import time,json,argparse,torch
from cp22_data import BUILD
from cp36_eval import assess
from train_cp22 import atomic_save


def main(a):
    d=BUILD/a.name;cfg=json.loads((d/'config.json').read_text());end=cfg['epochs']
    for e in range(a.start,end+1):
        while not (d/f'metrics{e}.json').exists():
            if time.time()-(d/'state.json').stat().st_mtime>900:raise RuntimeError('Training stopped')
            time.sleep(5)
        ck=d/f'e{e}.pt'
        if not ck.exists():
            state=torch.load(d/'last.pt',map_location='cpu',weights_only=True)
            if state['epoch']==e:
                atomic_save(ck,{k:v for k,v in state.items() if k not in ('train','opt')});print('saved',e,flush=True)
            del state
        if e%2==0:assess(d,[f'val{e}'],[.5,.85],['wbf','location','location_high','hybrid'])
    print('DONE',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('--start',type=int,default=10)
    main(p.parse_args())
