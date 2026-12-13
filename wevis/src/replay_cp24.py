"""CPU replay of the final quality model from cached, image-derived features."""
from pathlib import Path
from zipfile import ZIP_DEFLATED,ZipInfo,ZipFile
import hashlib,json
import numpy as np
from cp20_area_package import payload,parse
from cp20_cp18a_3fold import quantize_rows
from replay_release import ROOT, replay


def score(x,trees):
    if x.ndim!=2 or x.shape[1]!=trees['columns'] or not np.isfinite(x).all():raise ValueError('Feature matrix')
    y=np.full(len(x),trees['base'],dtype=float)
    def visit(tree,idx,rows):
        feature,border,left,right,value=tree[idx]
        if feature<0:
            y[rows]+=value
            return
        mask=x[rows,feature]<=border
        visit(tree,left,rows[mask]);visit(tree,right,rows[~mask])
    for tree in trees['trees']:visit(tree,0,np.arange(len(y)))
    return y.clip(0,1)


def txt_hash(archive):
    h=hashlib.sha256()
    for n in sorted(archive.namelist()):h.update(n.encode()+b'\0'+archive.read(n)+b'\0')
    return h.hexdigest()


def run(folder,out):
    replay(out)
    model=json.loads((folder/'ranker.json').read_text())
    data=np.load(folder/'evidence.npz',allow_pickle=False)
    with ZipFile(out/'47/results.zip') as f:
        p=parse(f)
        assert txt_hash(f)==model['input_hash']
    names=sorted(p);X=data['X']
    assert names==data['names'].tolist() and list(map(len,(p[n] for n in names)))==data['counts'].tolist()
    orig=np.array([row[5] for n in names for row in p[n]])
    np.testing.assert_array_equal(orig,X[:,0])
    q=score(X,model);fraction=model['fraction']
    conf=np.clip((1.-fraction)*orig+fraction*q,1.e-6,1.)
    i=0
    for n in names:
        for r in p[n]:r[5]=float(conf[i]);i+=1
    assert i==len(q)==38923
    candidate=out/'results.zip'
    with ZipFile(candidate,'w') as f:
        for n,rows in sorted(quantize_rows(p).items()):
            f.writestr(ZipInfo(n+'.txt'),payload(rows),compress_type=ZIP_DEFLATED,compresslevel=9)
    with ZipFile(candidate) as f:
        assert f.testzip() is None and len(f.namelist())==1000
        if txt_hash(f)!=model['result_hash']:raise ValueError('TXT content mismatch')
    print('Replayed CP24: 1000 TXT, 38923 detections, identical text contents.')
    print('ZIP SHA-256',hashlib.sha256(candidate.read_bytes()).hexdigest())

if __name__=='__main__':run(ROOT/'cp24',ROOT/'build')
