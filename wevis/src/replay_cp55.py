"""Rebuild both ensembles, then apply the frozen route. No prediction ZIP as input."""
from zipfile import ZipFile
from replay_cp36 import materialize,parse,txt_hash,ROOT,replay,read_json,deliver,digest
from cp55_route import transfer,ROUTE


def build(base,cp36,rank,release):
    manifest=read_json(cp36/'manifest.json')
    with ZipFile(base) as f:
        assert txt_hash(f)==manifest['base_txt'];old=parse(f)
    candidate=materialize(cp36,manifest,base,rank,release)
    merged=transfer(old,candidate)
    assert len(merged)==1000 and sum(map(len,merged.values()))==38923
    for n,b in old.items():
        key=lambda x:sorted(tuple(t) for t in x if int(t[0]) not in ROUTE['coordinate'])
        assert key(b)==key(merged[n]) and len(b)==len(merged[n])
    return merged


def run():
    out=ROOT/'build';info=read_json(ROOT/'cp55/manifest.json');assert ROUTE==info['route']
    replay(out);p=build(out/'47/results.zip',ROOT/'cp36',ROOT/'cp24',ROOT/'release')
    h=deliver(p,out/'results.zip');assert h==info['submission_txt']
    print('Verified CP55:',len(p),'TXT files;',sum(map(len,p.values())),'boxes; TXT SHA256',h)
    print('ZIP SHA256',digest(out/'results.zip'))
if __name__=='__main__':run()
