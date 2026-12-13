"""Run the two learned heads on the exact #47 replay. NumPy, Pillow only."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
import numpy as np
from cp25_geometry import adjust
from replay_cp24 import txt_hash, score, parse, payload, quantize_rows, ROOT, replay


def ranked(p,folder):
    model=json.loads((folder/'ranker.json').read_text())
    data=np.load(folder/'evidence.npz',allow_pickle=False)
    names=sorted(p);x=data['X'];counts=[len(p[n]) for n in names]
    assert data['counts'].tolist()==counts and data['names'].tolist()==names
    original=np.array([r[5] for n in names for r in p[n]])
    np.testing.assert_array_equal(original,x[:,0])
    frac=model['fraction']
    conf=np.clip((1.-frac)*original+frac*score(x,model),1e-6,1.)
    aligned={};i=0
    for n in names:
        aligned[n]=[[*r[:5],float(s)] for r,s in zip(p[n],conf[i:i+len(p[n])])];i+=len(p[n])
    assert i==len(conf)==38923
    return aligned


def load_bank(path,p):
    data=np.load(path,allow_pickle=False)
    assert data['names'].tolist()==sorted(p) and data['counts'].tolist()==[len(p[n]) for n in sorted(p)]
    x=data['offsets'];assert x.shape==(sum(map(len,p.values())),9) and np.isfinite(x).all()
    return dict(zip(sorted(p),np.split(x,np.cumsum(data['counts'])[:-1])))


def deliver(q,file):
    with ZipFile(file,'w') as z:
        for n,rows in sorted(quantize_rows(q).items()):
            z.writestr(ZipInfo(n+'.txt'),payload(rows),compress_type=ZIP_DEFLATED,compresslevel=9)
    with ZipFile(file) as z:
        assert len(z.namelist())==1000 and z.testzip() is None
        return txt_hash(z)


def run():
    out=ROOT/'build';folder=ROOT/'cp25'
    obj=json.loads((folder/'manifest.json').read_text(encoding='utf8'))
    replay(out)
    with ZipFile(out/'47/results.zip') as z:
        assert txt_hash(z)==obj['base_txt'];p=parse(z)
    sizes=json.loads((ROOT/'release/sizes.json').read_text())
    q=adjust(ranked(p,ROOT/'cp24'),sizes,load_bank(folder/'edges.npz',p),**obj['settings'])
    h=deliver(q,out/'results.zip')
    if h!=obj['submission_txt']:raise ValueError('TXT contents differ')
    print('Rebuilt and verified',len(q),'images,',sum(map(len,q.values())),'detections. TXT SHA256',h)
    print('Container SHA256 (zlib-dependent)',hashlib.sha256((out/'results.zip').read_bytes()).hexdigest())

if __name__=='__main__':run()
