"""Freeze the consensus rule before any test inference, then replay from cached pixel logits."""
import sys,json,gzip,shutil
from zipfile import ZipFile,ZIP_DEFLATED
from concurrent.futures import ThreadPoolExecutor
from cp22_data import ROOT,BUILD,WV,dump,read_image,sha
from cp20_area_package import parse
from replay_cp25 import deliver
from cp69 import boxes,encode,relocate
from cp71 import agree,np
from eval_cp70 import measure,correct,Net,torch,RUN
sys.path.insert(0,str(ROOT))
from competition import verify_archive

D=BUILD/'CP71-Consensus'
team=ROOT/'work/candidates/team-0625/results.zip'
old=BUILD/'CP37-E10-T5-58141'
src=old/'detector.json.gz'
ck=RUN/'e14.pt'
coef=BUILD/'cp69/model.json'
sizes=WV/'release/sizes.json'


def load(f):
    return json.loads(f.read_text(encoding='utf8'))


def freeze():
    audit=load(BUILD/'cp71/scores.json')
    for a in audit.values():
        assert all(a['three'][k]>a['base'][k] for k in ['primary','alternative'])
    cfg=dict(mode='three',amount=.6,sigma=1.,movement=.65,inputs={k.name:sha(k) for k in [team,src,ck,coef,sizes]},audit=sha(BUILD/'cp71/scores.json'))
    assert cfg['inputs']['results.zip']=='f8bc1d82f212eb538633eebf0cf2302b34b9d9102e4f96f77ce63f02e702dc38'
    assert cfg['inputs'][src.name]==load(old/'manifest.json')['detector']
    D.mkdir(exist_ok=True)
    frozen=D/'frozen.json'
    if frozen.exists():
        assert cfg==load(frozen)
    else:
        dump(frozen,cfg)
    return cfg


def pixels(p,dims):
    root=ROOT/'data/Test1000'
    names={f.stem:f.name for f in (root/'visible').iterdir() if f.suffix.lower() in ['.jpg','.png']}
    assert set(p)==set(names)==set(dims)
    model=Net().cuda().eval()
    model.load_state_dict(torch.load(ck,weights_only=True,map_location='cuda'))
    torch.set_num_threads(2)
    def load_one(n):
        im=read_image(root,names[n])
        assert tuple(dims[n])==im.shape[1::-1]
        return im
    names_sorted=sorted(names)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i in range(0,len(names),25):
            ns=names_sorted[i:i+25]
            f=D/f'logits-{i:04d}.npz'
            if not f.exists():
                batch={n:measure(model,im,p[n]) for n,im in zip(ns,pool.map(load_one,ns))}
                tmp=f.with_suffix('.tmp.npz')
                np.savez_compressed(tmp,**batch)
                tmp.replace(f)
            if (i+25)%100==0:
                print('Test inference',i+25,flush=True)


def build():
    cfg=freeze()
    dims=load(sizes)
    with ZipFile(team) as z:
        p=parse(z)
    pixels(p,dims)
    aux=json.loads(gzip.decompress(src.read_bytes()))
    beta=load(coef)
    result={}
    for f in sorted(D.glob('logits-*.npz')):
        with np.load(f,allow_pickle=False) as bank:
            for n in bank.files:
                v=p[n]
                if not v:
                    result[n]=[]
                    continue
                a=boxes(v)
                y=correct(v,dims[n],bank[n],cfg['sigma'],cfg['amount'])
                b=relocate(a,encode(a,dims[n],aux[n]),beta,cfg['movement'])
                result[n]=agree(v,b,y,cfg['mode'])
    assert set(p)==set(result)==set(aux)
    out=D/'results.zip'
    h=deliver(result,out)
    verify_archive(out)
    with ZipFile(out) as z:
        after=parse(z)
    changed=0
    for n in p:
        a=boxes(p[n])
        b=boxes(after[n])
        assert np.array_equal(a[:,[0,5]],b[:,[0,5]])
        assert (b[:,3:5]>0).all()
        changed+=int((a[:,1:5]!=b[:,1:5]).any(1).sum())
    manifest=dict(sha256=sha(out),txt=h,changed=changed,count=sum(map(len,p.values())))
    dump(D/'manifest.json',manifest)
    print(manifest)
    review=ROOT/'work/review/CP71-Consensus'
    review.mkdir(exist_ok=True,parents=True)
    with ZipFile(review/'CP71-source.zip','w',compression=ZIP_DEFLATED) as z:
        for f in ['cp68.py','cp69.py','train_cp69.py','cp70.py','eval_cp70.py','cp71.py','package_cp71.py']:
            z.write(WV/'src'/f,f)
        for f in [ck,coef,D/'manifest.json',D/'frozen.json',BUILD/'cp71/scores.json']:
            z.write(f,f.name)
        z.writestr('README.md','CP71 团队预测后处理。需在 WeVis 工程内运行 package_cp71.py，另备 Test1000 图像、H2 预测、队内 0.625 输入包及上游脚本。此归档保留新模型和参数，不含测试原图或上游模型。')
    return manifest


if __name__=='__main__':
    build()
