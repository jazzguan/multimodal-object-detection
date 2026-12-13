"""Fetch pinned public model files, checking ranges and SHA-256 before use."""
from pathlib import Path
import time,hashlib,json,urllib.request as web
from concurrent.futures import ThreadPoolExecutor

REPO='tencent/WeVisOne-VL-2B'
REV='fcf8c8ca7fa481b514005ef591c8b72bed39618a'
DIR=Path(__file__).resolve().parents[2]/'work/external/wevis-one-2b'


def response(url,headers=None):
    return web.urlopen(web.Request(url,headers={'User-Agent':'WeVis-Research/1.0',**(headers or {})}),timeout=90)


def verify(p,row):
    if p.stat().st_size!=row['size']:return False
    use_lfs='lfs' in row
    h=hashlib.sha256() if use_lfs else hashlib.sha1()
    if not use_lfs:h.update(f'blob {p.stat().st_size}\0'.encode())
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()==(row['lfs']['sha256'] if use_lfs else row['blobId'])


def block(url,part,start,stop):
    for attempt in range(8):
        offset=part.stat().st_size if part.exists() else 0
        left=start+offset
        if left==stop:return
        try:
            with response(url,{'Range':f'bytes={left}-{stop-1}'}) as f:
                valid=f.status==206 and f.headers.get('Content-Range','').startswith(f'bytes {left}-{stop-1}/')
                if not valid:raise IOError(f'invalid range: {left}-{stop-1}, HTTP {f.status}')
                with part.open('ab') as out:
                    for chunk in iter(lambda:f.read(512*1024),b''):out.write(chunk)
            if part.stat().st_size==stop-start:return
        except Exception as exc:print('retry',part.name,attempt,type(exc).__name__,flush=True)
        time.sleep(min(2**attempt,20))
    raise RuntimeError('Cannot complete '+str(part))


def retrieve(row):
    name=row['rfilename'];p=DIR/name
    assert p.parent==DIR
    if p.exists():
        if not verify(p,row):raise RuntimeError('Local checksum mismatch '+name)
        return
    url=f'https://huggingface.co/{REPO}/resolve/{REV}/{name}'
    tmp=DIR/(name+'.tmp');size=row['size']
    if size<16*2**20:
        for attempt in range(4):
            try:
                with response(url) as f:tmp.write_bytes(f.read())
                if verify(tmp,row):break
            except Exception as err:print(name,type(err).__name__,flush=True)
    else:
        start=time.time();width=48*2**20;parts=[]
        with ThreadPoolExecutor(max_workers=3) as pool:
            jobs=[]
            for i in range(0,size,width):
                part=DIR/f'{name}.s{i:012d}'
                jobs.append(pool.submit(block,url,part,i,min(size,i+width)));parts.append(part)
            for j,task in enumerate(jobs,1):
                task.result();print('part',j,len(jobs),round(time.time()-start,2),flush=True)
        with tmp.open('wb') as out:
            for f in parts:
                with f.open('rb') as src:
                    for a in iter(lambda:src.read(1024*1024),b''):out.write(a)
    if not verify(tmp,row):raise RuntimeError('Verification failed '+name)
    tmp.replace(p);print('verified',name,p.stat().st_size,flush=True)
    if size>=16*2**20:
        for f in parts:f.unlink()


if __name__=='__main__':
    DIR.mkdir(exist_ok=True,parents=True)
    with response(f'https://huggingface.co/api/models/{REPO}/revision/{REV}?blobs=true') as reply:data=json.load(reply)
    assert data['sha']==REV
    wanted={'config.json','generation_config.json','tokenizer.json','tokenizer_config.json','processor_config.json','chat_template.jinja','LICENSE','model.safetensors'}
    info=[v for v in data['siblings'] if v['rfilename'] in wanted]
    assert {r['rfilename'] for r in info}==wanted
    for item in sorted(info,key=lambda r:r['size']):retrieve(item)
