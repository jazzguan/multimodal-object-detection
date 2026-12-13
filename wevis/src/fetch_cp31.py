"""Fetch the immutable, public image-model files, verifying the LFS hash."""
from concurrent.futures import ThreadPoolExecutor
import hashlib,json,urllib.request as http,shutil
from pathlib import Path

REPO='facebook/sam2.1-hiera-tiny'
REV='de431c4043854a71d8101e17995dfe596bf101a5'
DIR=Path(__file__).resolve().parents[2]/'work/external/sam21-tiny'


def get(url):
    req=http.Request(url,headers={'User-Agent':'WeVis-research/1.0'})
    return http.urlopen(req,timeout=90)


def fetch(info):
    name=info['rfilename'];dest=DIR/name;tmp=dest.with_suffix('.partial')
    assert dest.parent==DIR
    if not dest.exists():
        with get('https://huggingface.co/'+REPO+'/resolve/'+REV+'/'+name) as stream,tmp.open('wb') as f:
            shutil.copyfileobj(stream,f,1024*1024)
    p=dest if dest.exists() else tmp
    h=hashlib.sha256(p.read_bytes()).hexdigest()
    if p.stat().st_size!=info['size'] or ('lfs' in info and h!=info['lfs']['sha256']):raise RuntimeError('Hash mismatch: '+name)
    if p==tmp:p.replace(dest)
    print(name,h,dest.stat().st_size,flush=True)

if __name__=='__main__':
    DIR.mkdir(exist_ok=True,parents=True)
    with get('https://huggingface.co/api/models/'+REPO+'/revision/'+REV+'?blobs=true') as resp:meta=json.load(resp)
    assert meta['sha']==REV
    files=[r for r in meta['siblings'] if r['rfilename'] in ['config.json','processor_config.json','preprocessor_config.json','model.safetensors']]
    assert len(files)==4 and 'lfs' in next(r for r in files if r['rfilename']=='model.safetensors')
    print(files,flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(fetch,files))
