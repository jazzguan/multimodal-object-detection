"""CP47 reference dictionary: object crops from training annotations only."""
import argparse,time
import numpy as np
from cp28_embeddings import encode,OUT,load_encoder,PRETRAINED,PRETRAINED_SHA,crop,ThreadPoolExecutor,torch
from cp22_data import CACHE, BUILD, sha, SPLIT, split, labels
from cp45_panels import read

D=BUILD/'cp47'


def inventory(part='fit'):
    names=sorted(split()[1] if part=='fit' else split()[2]);doc=read(CACHE/('fit.json' if part=='fit' else 'holdout.json'))
    assert doc['split_sha256']==sha(SPLIT) and sorted(doc['images'])==names
    return {n:sorted(set(map(tuple,doc['images'][n]['labels']))) for n in names}


def collect(part,bs):
    start=time.time();torch.set_num_threads(3);torch.cuda.set_per_process_memory_fraction(.18)
    refs=inventory(part);D.mkdir(parents=True,exist_ok=True);dest=D/(part+'.npz')
    if dest.exists():raise ValueError('Already built: '+str(dest))
    net=load_encoder(PRETRAINED).cuda().eval();names=sorted(refs);emb=[]
    def chips(n):
        im=np.load(CACHE/(n+'.npy'),mmap_mode='r');rgb=np.ascontiguousarray(im[:,:,:3])
        return [crop(rgb,r[1:5],192) for r in refs[n]]
    def process(buf):emb.append(encode(net,np.stack(buf)))
    with ThreadPoolExecutor(4) as workers:
        pending=[]
        for j in range(0,len(names),24):
            for a in workers.map(chips,names[j:j+24]):
                pending.extend(a)
                while len(pending)>=bs:process(pending[:bs]);del pending[:bs]
            if j%240==0:print('bank',j,len(names),len(emb)*bs,round(time.time()-start,1),round(torch.cuda.max_memory_allocated()/2**20),flush=True)
        if pending:process(pending)
    x=np.vstack(emb);rows=np.asarray([r for n in names for r in refs[n]],float);index=np.repeat(np.asarray(names),[len(refs[n]) for n in names])
    assert x.shape==(len(rows),9,384) and np.isfinite(x).all();tmp=D/(part+'.part.npz')
    np.savez(tmp,x=x,rows=rows,names=index,split=sha(SPLIT),encoder=PRETRAINED_SHA,side=192);tmp.replace(dest)
    print('ready',part,x.shape,round(time.time()-start,1),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--part',choices=('fit','holdout'),default='fit');parser.add_argument('--batch',type=int,default=48);a=parser.parse_args();collect(a.part,a.batch)
