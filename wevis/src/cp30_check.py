"""Run paired H2 validation, reporting with/without the rare UAV class."""
import argparse,json
from types import SimpleNamespace
from cp22_data import BUILD,dump
from cp30_complement import evaluate as complement
from cp30_blend_eval import evaluate as blend
from cp33_learn import verify


def ap_excluding(m,skip=10):
    a=[v['ap'] for i,v in m['per_class'].items() if v and int(i)!=skip]
    return sum(a)/len(a)


def record(src,base):
    m=src['metrics'];d=src['delta']
    return dict(delta=d['map50_95'],no_uav=ap_excluding(m)-ap_excluding(base),
                weighted=d['gt_weighted'],small75=d['small_ap75'],ap75=d['map75'],
                positive=sum(v>0 for v in d['folds']),
                by_class={int(i):v['ap']-base['per_class'][i]['ap'] for i,v in m['per_class'].items() if v})


def run(name,epoch):
    d=BUILD/name
    assert (d/f'val{epoch}.json').is_file()
    if not (d/f'complement{epoch}.json').exists():complement(d,epoch)
    if not (d/f'blend-two400-e{epoch}.json').exists():blend(name,[epoch])
    learned=d/f'cp33-val{epoch}/report.json'
    if not learned.exists() or 'three53' not in json.loads(learned.read_text()):verify(SimpleNamespace(name=name,key=f'val{epoch}'))
    out={};learn=json.loads(learned.read_text())
    for t in ['two400','three53']:
        simple=json.loads((d/f'blend-{t}-e{epoch}.json').read_text())
        for k,v in simple['tests'].items():out.setdefault('fixed_'+k,{})[t]=record(v,simple['base'])
        for k,v in learn['tests'].items():out.setdefault('learned_'+k,{})[t]=record(v[t],learn[t])
    dump(d/f'audit-{epoch}.json',out)
    for k,p in out.items():
        print('audit',epoch,k,*[round(rec[v],5) for rec in p.values() for v in ['delta','no_uav','weighted']],flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--name',required=True);cli.add_argument('--epoch',nargs='+',type=int,required=True)
    args=cli.parse_args()
    for e in args.epoch:run(args.name,e)
