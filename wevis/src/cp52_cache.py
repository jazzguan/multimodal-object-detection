"""CP52: cache frozen WeVisOne 1920/896 features, with independent INT8 blocks."""
from concurrent.futures import ThreadPoolExecutor
import argparse,time,shutil,json
from cp32_cache import image_list,prepare,processor,encode,BASE,BUILD,load_model,SHA,sha,torch,dump

ROOT52=BUILD/'cp52-native'
CONF=dict(rgb=1920,ir_depth=896,color=True,base=SHA,block=64,format=1)

def where(n,flip=False,test=False):
    return ROOT52/('test' if test else 'train')/('mirror' if flip else 'normal')/(n+'.pt')

def pack(data):
    x=data['visual'].float().unflatten(-1,(-1,64));s=x.abs().amax(-1,keepdim=True).clamp_min_(1e-7)/127
    return dict(grid=data['grid'],q=(x/s).round().clamp_(-127,127).to(torch.int8),s=s.half())

def unpack(data,device='cpu'):
    q=data['q'].to(device);s=data['s'].to(device)
    assert q.shape==(4,int(data['grid'].prod(1).sum())//4,32,64)
    return dict(grid=data['grid'],visual=(q.float()*s).flatten(2).bfloat16())

def fetch(n,flip=False,test=False,device='cpu'):
    return unpack(torch.load(where(n,flip,test),map_location='cpu',weights_only=True),device)

def store(path,data,verify):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.part')
    obj=pack(data);torch.save(obj,tmp)
    if verify:
        y=unpack(torch.load(tmp,map_location='cpu',weights_only=True))['visual'].float();x=data['visual'].float()
        err=(y-x).flatten(1).norm(dim=1)/x.flatten(1).norm(dim=1)
        print('relative RMS by layer',err.tolist(), 'MB',round(tmp.stat().st_size/1e6,1),flush=True)
        assert err.max()<.015 and y.isfinite().all()
    tmp.replace(path)

def run(a):
    torch.set_num_threads(3);torch.cuda.set_per_process_memory_fraction(.78)
    manifest=ROOT52/'config.json'
    if manifest.exists():assert json.loads(manifest.read_text())==CONF
    else:dump(manifest,CONF)
    assert sha(BASE/'model.safetensors')==SHA
    proc=processor();model=load_model().model;del model.language_model
    model.visual.cuda().eval();start=time.time()
    for subset in a.split:
        test=subset=='test';files=image_list(subset)
        for flip in a.flip:
            ids=sorted(files)[:a.limit];pending=[n for n in ids if not where(n,flip,test).is_file()]
            print('cache',subset,flip,len(pending),flush=True)
            if not pending:continue
            if shutil.disk_usage(ROOT52).free<15e9+len(pending)*25.5e6:raise RuntimeError('insufficient disk headroom')
            def make(n):return prepare(proc,files[n],edge=1920,sensor=896,flip=flip,color=True,test=test)
            with ThreadPoolExecutor(2) as input_,ThreadPoolExecutor(1) as output:
                futures={n:input_.submit(make,n) for n in pending[:3]};writing=None;t=time.time()
                for j,n in enumerate(pending):
                    batch=futures.pop(n).result()
                    if j+3<len(pending):futures[pending[j+3]]=input_.submit(make,pending[j+3])
                    d=encode(model,batch,'cuda');assert d['grid'].tolist() in ([[1,68,120],[1,32,56],[1,32,56]],[[1,22,40]]*3)
                    if writing:writing.result()
                    writing=output.submit(store,where(n,flip,test),d,j in [0,1,100] or j%500==499)
                    if j==0 or (j+1)%100==0 or j+1==len(pending):
                        state=dict(part=subset,flip=flip,count=j+1,pending_initial=len(pending),seconds=round(time.time()-t,1),total_seconds=round(time.time()-start,1),peak=round(torch.cuda.max_memory_allocated()/2**20))
                        dump(ROOT52/'cache_state.json',state);print(state,flush=True)
                writing.result()
    print('DONE',round(time.time()-start,1),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--split',nargs='+',choices=['fit','val','test'],default=['fit','val']);p.add_argument('--flip',nargs='+',type=int,choices=[0,1],default=[0]);p.add_argument('--limit',type=int);run(p.parse_args())
