"""CPU replay of the locked CP65 or CP66 experiment on the CP55 prior."""
import gzip,json
from cp30_fusion import merge
from replay_cp55 import ROOT,build,deliver,digest,read_json,replay


def combine(prior,folder):
    cfg=read_json(folder/'decision.json')
    assert cfg['fusion']==digest(ROOT/'src/cp30_fusion.py')
    bank=json.loads(gzip.decompress((folder/'detector.json.gz').read_bytes()))
    assert set(bank)==set(prior) and len(bank)==1000
    return merge(prior,bank,**cfg['merge'])


def run():
    out=ROOT/'build';folder=ROOT/'cp66';manifest=read_json(folder/'manifest.json')
    assert manifest['detector']==digest(folder/'detector.json.gz')
    replay(out)
    prior=build(out/'47/results.zip',ROOT/'cp36',ROOT/'cp24',ROOT/'release')
    pred=combine(prior,folder);h=deliver(pred,out/'results.zip')
    assert h==manifest['submission_txt'] and len(pred)==1000
    print('Verified',manifest['name'],len(pred),'TXT files;',sum(map(len,pred.values())),'boxes; TXT SHA256',h)

if __name__=='__main__':run()
