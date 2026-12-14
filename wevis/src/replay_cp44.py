"""Recreate the #47 ensemble, then apply the fixed CP44 scene specialists on CPU."""
import hashlib,gzip,json
from zipfile import ZipFile
from replay_cp25 import parse,txt_hash,deliver,replay,ROOT
from cp44_specialists import combine,lookup,pool


def materialize(src,folder,manifest):
    with ZipFile(src) as z:
        assert txt_hash(z)==manifest['baseline'];p=parse(z)
    data=(folder/'specialists.json.gz').read_bytes()
    assert hashlib.sha256(data).hexdigest()==manifest['evidence']
    d=json.loads(gzip.decompress(data));assert sorted(p)==sorted(d) and len(p)==1000
    q={n:combine(p[n],pool(v['evidence']),lookup(p[n],v['uav']),**manifest['settings']) for n,v in d.items()}
    for n,rows in q.items():
        assert len(rows)<=100 and all(0<r[5]<=1 for r in rows)
        old=set(tuple(r) for r in p[n] if r[0] not in (4,8,10))
        assert all(tuple(r) in old for r in rows if r[0] not in (4,8,10))
    return q


def run():
    folder=ROOT/'cp44';out=ROOT/'build';cfg=json.loads((folder/'manifest.json').read_text())
    replay(out);q=materialize(out/'47/results.zip',folder,cfg)
    assert sum(map(len,q.values()))==cfg['boxes']
    txt=deliver(q,out/'results.zip');assert txt==cfg['submission_txt']
    print('Verified',cfg['name'],len(q),'TXT files,',cfg['boxes'],'boxes. TXT SHA256',txt)
    print('ZIP SHA256',hashlib.sha256((out/'results.zip').read_bytes()).hexdigest())

if __name__=='__main__':run()
