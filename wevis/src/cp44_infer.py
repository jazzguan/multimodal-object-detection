"""Frozen CP44 per-image inference. No class labels or cohort estimates on Test1000."""
from cp44_freeze import DEST,BUILD,ROOT,WV,freeze,read,dump,split,sha
from cp22_data import CACHE,labels,read_image
from cp43_keypoints import extract
from cp43_scene import infer
from cp41_index import index,describe,C
from cp40_background import layers,background,descriptor,images
from cp40_local import Local,channels,refine
from replay_cp24 import parse,txt_hash
from zipfile import ZipFile
from concurrent.futures import ThreadPoolExecutor
import numpy as np,torch,time,gzip,json


def query_features(im):
    # Mirror the RootSIFT quantization of cp43_keypoints.cache at deployment.
    pts,des=extract(im)
    return pts,np.rint(des*512).clip(0,255).astype('uint8').astype('f')


def run():
    lock=freeze();torch.set_num_threads(2);train=sorted(split()[1]);seen=set(train);frozen=read(WV/'release/sizes.json')
    with ZipFile(BUILD.parent/'47/results.zip') as f:
        assert txt_hash(f)==lock['baseline'];prior=parse(f)
    names=sorted(prior);assert not seen&set(names) and len(names)==len(frozen)==1000
    inputs=ROOT/'data/Test1000';files={p.stem:p.name for p in (inputs/'visible').iterdir() if p.stem in prior}
    assert sorted(files)==names
    small=images();supports=[n for n in train if n in small]
    bank=np.stack([descriptor(small[n]) for n in supports]);refs=[layers(small[n]) for n in supports]
    net=Local().eval();ck=torch.load(BUILD/'cp40/local-v1/f0.pt',map_location='cpu',weights_only=True)
    assert ck['config']['split']==lock['split'] and ck['config']['fold']==0
    net.load_state_dict(ck['net']);del small
    def fetch(n):
        if n not in seen:raise ValueError('Not in the training bank')
        return np.load(CACHE/(n+'.npy'),mmap_mode='r'),np.unique(labels(n),axis=0)
    def uav(im,n):
        if im.shape[1]!=640:return None
        rows=[r for r in prior[n] if r[0]==10]
        if not rows:return []
        bg,mad,_=background(im,bank,refs)
        return refine(net,channels(im,bg,mad),rows,'cpu')
    data=np.load(BUILD/'cp41/train.npz');keys=list(data['names']);vec=data['v'];start=time.time()
    def visual(n):return describe(C/'test/normal'/(n+'.pt'))
    def one(n):
        im=read_image(inputs,files[n]);assert list(im.shape[1::-1])==list(frozen[n])
        hits=infer(im,query_features(im),neighbors[n],fetch)
        return dict(evidence=hits,uav=uav(im,n))
    result={};identity=sha(DEST/'decision.json')+sha(__file__)
    with ThreadPoolExecutor(4) as pool:
        for j in range(0,len(names),100):
            chunk=names[j:j+100];cache=DEST/f'inference-aligned/{j}.json'
            if not cache.is_file():
                deadline=time.monotonic()+600
                while not all((C/'test/normal'/(n+'.pt')).exists() for n in chunk):
                    if time.monotonic()>deadline:raise TimeoutError('Vision feature extraction has stalled')
                    time.sleep(2.)
                query=np.stack(list(pool.map(visual,chunk)))
                neighbors=index(keys+chunk,np.vstack([vec,query]),train,chunk)
                part=dict(zip(chunk,pool.map(one,chunk),strict=True))
                dump(cache,dict(identity=identity,rows=part))
            payload=read(cache);assert payload['identity']==identity and sorted(payload['rows'])==chunk
            result.update(payload['rows']);print(len(result),len(names),round(time.time()-start,1),flush=True)
    assert sorted(result)==names
    blob=gzip.compress(json.dumps(result,separators=(',',':'),allow_nan=False).encode(),mtime=0)
    datafile=DEST/'specialists.json.gz';datafile.write_bytes(blob)
    dump(DEST/'inference.json',dict(identity=identity,images=len(result),sha=sha(datafile)))

if __name__=='__main__':run()
