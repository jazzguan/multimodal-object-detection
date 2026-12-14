"""Two frozen proposals for the course. CPU replay uses the same CP55 merge as validation."""
import gzip,json
from cp22_data import BUILD, WV, sha, dump
from cp45_panels import read
from train_cp66 import CONTROL,RUN

NAMES={'kd':'CP65-KD-E2','native':'CP66-Tile-E3'}


def freeze(kind):
    d=BUILD/NAMES[kind];d.mkdir(exist_ok=True)
    path=CONTROL/'student-e2.pt' if kind=='kd' else RUN/'native-e3.pt'
    scores=CONTROL/'metrics2.json' if kind=='kd' else RUN/'comparison.json'
    cfg=dict(name=d.name,kind=kind,checkpoint=sha(path),validation=sha(scores),
             prior=sha(BUILD/'CP55-Route-57110/manifest.json'),fusion=sha(WV/'src/cp30_fusion.py'),
             merge=dict(weight=.25,confidence=.2,add=.18),implementation=sha(__file__))
    if kind=='native':cfg['tile_code']=sha(WV/'src/cp66_tiles.py')
    if (d/'decision.json').exists():assert read(d/'decision.json')==cfg
    else:dump(d/'decision.json',cfg)
    return d


def infer(kind):
    import torch
    from cp30_views import sources, infer as full
    from cp65_restore import restore
    torch.set_num_threads(3);torch.set_float32_matmul_precision('high')
    d=freeze(kind);p=d/'detector.json.gz'
    if p.exists():raise FileExistsError(p)
    files=sources(0,True)
    if kind=='kd':
        model=restore('student',2)
        pred=full(model,sorted(files),files,True,(1152,704,False,False),4,.002,100)
    else:
        from cp66_tiles import detect
        pred=detect(files,test=True)['native']
    assert set(pred)==set(files) and len(pred)==1000
    tmp=p.with_suffix('.tmp')
    tmp.write_bytes(gzip.compress(json.dumps(pred,allow_nan=False,separators=(',',':')).encode(),mtime=0))
    tmp.replace(p)
    print(d.name,'finished',len(pred),sha(p),flush=True)


if __name__=='__main__':
    import argparse
    a=argparse.ArgumentParser();a.add_argument('kind',choices=NAMES);infer(a.parse_args().kind)
