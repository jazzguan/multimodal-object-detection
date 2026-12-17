"""Transfer a box quality estimator without altering the team's detections."""
import json
import gzip
import hashlib
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
from pathlib import Path
import numpy as np


def boxes(rows):
    return np.array(sorted(rows, key=lambda row: -row[5]), float).reshape(-1, 6)


def overlap(a,b):
    def corners(x):
        return x[:,1:3]-x[:,3:5]/2, x[:,1:3]+x[:,3:5]/2
    x,y=corners(a)
    l,r=corners(b)
    i=(np.minimum(y[:,None],r)-np.maximum(x[:,None],l)).clip(0).prod(2)
    return i/(a[:,3,None]*a[:,4,None]+b[:,3]*b[:,4]-i).clip(1e-10)


def features(a, size, aux):
    c,x,y,w,h,s=a.T
    w=w.clip(1e-6)
    h=h.clip(1e-6)
    px=w*size[0]
    py=h*size[1]
    same=c[:,None]==c
    prior=np.tri(len(a),k=-1,dtype=bool)
    ov=overlap(a,a)
    np.fill_diagonal(ov,0)
    gap=np.minimum.reduce([x-w/2,1-x-w/2,y-h/2,1-y-h/2])
    short=np.log(np.minimum(px,py).clip(1))
    mass=np.minimum(s/.30,1)
    X=[s,np.sqrt(s),np.log(s.clip(1e-7)),np.log((1-s).clip(.01)),
       short,short.clip(2,4),np.log(w*h),np.log(px/py),abs(np.log(px/py)),
       y,abs(y-.5),gap.clip(0,.04), np.log1p(same@mass),np.log1p((same&prior)@mass)]
    for mask in (same&prior,same&~prior,~same):
        u=ov*mask
        X.extend([u.max(1),(u*s).max(1),(u>.38).sum(1).clip(0,2)])
    if aux is not None:
        b=boxes(aux)
        b=np.vstack([b,np.zeros(6)])
        match=overlap(a,b)*(c[:,None]==b[:,0])
        k=np.arange(len(a))
        j=(match*(.02+b[:,5])**.4).argmax(1)
        q=match[k,j]
        prev=np.maximum.accumulate(np.vstack([np.zeros(len(b)),match]),0)[k,j]
        t=b[j,5]*(q>.40)*(prev<np.maximum(.42,q-.18))
        X.extend([t,q,q*t,q*q*np.sqrt(t),np.log(.02+t),np.maximum(q-prev,0)])
    return np.stack(X,1)


def sigmoid(z):
    return 1/(1+np.exp(-z.clip(-25,25)))


def fit(x,h):
    # Conditional quality among hits, and probability of a hit at IoU .50.
    mu=x.mean(0)
    sd=x.std(0).clip(.0001)
    z=np.c_[np.ones(len(x)), ((x-mu)/sd).clip(-4,4)]
    weights=[]
    for y,mask in [(h[:,0],np.ones(len(x))), (h.mean(1),h[:,0])]:
        w=np.zeros(z.shape[1])
        reg=np.diag([1.]+[45.]*(len(w)-1))
        for _ in range(12):
            p=sigmoid(z@w)
            grad=z.T@(mask*(p-y))+reg@w
            w-=np.linalg.solve((z.T*(mask*p*(1-p)))@z+reg,grad)
        weights.append(w.tolist())
    return dict(mu=mu.tolist(),sd=sd.tolist(),weights=weights)


def predict(x,model):
    z=np.c_[np.ones(len(x)),((x-model['mu'])/model['sd']).clip(-4,4)]
    return sigmoid(z@np.asarray(model['weights']).T)


def update(a,p,mode,alpha,classes=None):
    a=a.copy()
    r=p[:,1] if mode=='quality' else p.prod(1)
    use=np.isin(a[:,0],classes) if classes is not None else np.ones(len(a),bool)
    a[use,5]=a[use,5].clip(1e-6)**(1-alpha)*r[use].clip(1e-6)**alpha
    return sorted(a.tolist(),key=lambda row:-row[5])


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replay(root,out):
    m=json.loads((root/'model.json').read_text())
    for name,digest in m['inputs'].items():
        assert sha(root/name)==digest
    sizes=json.loads((root/'sizes.json').read_text())
    aux=json.loads(gzip.decompress((root/'detector.json.gz').read_bytes())) if m['use_h2'] else None
    digest=hashlib.sha256()
    count=0
    with ZipFile(root/'team.zip') as src, ZipFile(out,'w') as dest:
        assert len(src.namelist())==len(sizes)==1000
        assert set(src.namelist())=={n+'.txt' for n in sizes}
        for n,size in sorted(sizes.items()):
            name=n+'.txt'
            a=boxes([list(map(float,line.split())) for line in src.read(name).splitlines() if line.strip()])
            assert len(a)<=100
            rows=[]
            if len(a):
                f=features(a,size,aux[n] if aux is not None else None)
                rows=update(a,predict(f,m['model']),m['mode'],m['alpha'],m['classes'])
                assert sorted(tuple(v[:5]) for v in rows)==sorted(tuple(v[:5]) for v in a)
            data='\n'.join(' '.join([str(int(r[0])),*(f'{v:.6f}' for v in r[1:])]) for r in rows).encode()
            count+=len(rows)
            digest.update(name.encode()+b'\0'+data+b'\0')
            dest.writestr(ZipInfo(name),data,compress_type=ZIP_DEFLATED,compresslevel=9)
    print('1000 images,',count,'boxes. TXT digest',digest.hexdigest())
    if (root/'txt.sha256').is_file():
        assert digest.hexdigest()==(root/'txt.sha256').read_text().strip()
    return digest.hexdigest()


if __name__=='__main__':
    replay(Path(__file__).resolve().parent,Path('results.zip'))
