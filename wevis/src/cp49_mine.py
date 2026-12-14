"""Build real hard negatives on each training image with an early detector.
The H2 source is trained on the same 1,600 pictures; none of Fold 0 is used.
This is candidate mining for the training set, not an out-of-fold evaluation.
"""
import time,argparse
from cp30_views import load,infer,BUILD,split,sha,dump,torch
from cp45_panels import H2,read


def mine(epoch,bs):
    t=time.time();torch.set_num_threads(3);model,e,conf=load(H2,'e'+str(epoch));assert e==epoch and conf['fold']==0
    meta,tr,val=split();names=sorted(tr);files={n:meta[n]['name'] for n in names}
    dest=BUILD/f'cp49/mine-e{e}.json';spec=dict(split=conf['split_sha'],epoch=e,model=sha(H2/f'e{e}.pt'),batch=bs,flip=True,top=64,cut=.006)
    doc=read(dest) if dest.exists() else dict(spec=spec,records={});assert doc['spec']==spec
    todo=[n for n in names if n not in doc['records']]
    for j in range(0,len(todo),160):
        pred=infer(model,todo[j:j+160],files,False,(1152,704,True,False),bs,.006,64)
        doc['records'].update(pred);dump(dest,doc);print('mined',len(doc['records']),len(names),round(time.time()-t,1),flush=True)
    assert set(doc['records'])==set(tr) and not set(tr)&set(val)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--epoch',type=int,default=4);parser.add_argument('--batch',type=int,default=6);a=parser.parse_args();mine(a.epoch,a.batch)
