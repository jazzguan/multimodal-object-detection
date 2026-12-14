"""Second CP63 encoder. Use only the public COCO Swin-T backbone and input projections."""
import time, shutil
from torchvision.models import swin_t
from torchvision.ops.misc import Permute
from cp63_cache import (ROOT, BUILD, SPLIT, H, W, torch, nn, sha, read, dump, split,
                        encode, read_one, Path)

DIR=BUILD/'cp63-swin-v1'
WEIGHTS=ROOT/'work/external/Co-DETR/models/co_deformable_detr_swin_tiny_3x_coco.pth'
DIGEST='d17c44e23a9d9361d713c4b0b445572babdb4b04d392101858de9736973d4251'

def convert(key):
    i,k=key.split('.',1);i=int(i)
    if i==0:return 'backbone.patch_embed.'+k.replace('0.','proj.',1).replace('2.','norm.',1)
    if i%2==0:return f'backbone.layers.{i//2-1}.downsample.'+k
    return f'backbone.layers.{i//2}.blocks.'+k.replace('mlp.0.', 'mlp.fc1.').replace('mlp.3.', 'mlp.fc2.')

def init():
    assert sha(WEIGHTS)==DIGEST
    raw=torch.load(WEIGHTS,map_location='cpu',weights_only=True);raw=raw.get('state_dict',raw)
    body=swin_t(weights=None).features
    weights={}
    for k,v in body.state_dict().items():
        w=raw[convert(k)]
        if k.endswith('relative_position_index'):
            assert torch.equal(v,w.reshape_as(v));w=v
        weights[k]=w
    body.load_state_dict(weights,strict=True)
    proj=nn.ModuleList()
    for i,c in enumerate((192,384,768)):
        m=nn.Sequential(nn.LayerNorm(c),Permute([0,3,1,2]),nn.Conv2d(c,256,1,bias=False),nn.GroupNorm(32,256))
        src={'0':f'backbone.norm{i+1}','2':f'neck.convs.{i}.conv','3':f'neck.convs.{i}.gn'}
        m.load_state_dict({k:raw[src[k[0]]+k[1:]] for k in m.state_dict()},strict=True);proj.append(m)
    return [x.requires_grad_(False).eval().cuda() for x in (body,proj)]


def main():
    torch.set_num_threads(2);_,tr,va=split();start=time.time();DIR.mkdir(exist_ok=True)
    cfg=dict(weights=DIGEST,split=sha(SPLIT),size=[H,W],source=sha(__file__),base=sha(Path(__file__).with_name('cp63_cache.py')))
    if (DIR/'config.json').exists():assert read(DIR/'config.json')==cfg
    else:dump(DIR/'config.json',cfg)
    names=sorted(tr)+sorted(va);todo=[n for n in names if not (DIR/(n+'.pt')).exists()]
    assert shutil.disk_usage(DIR).free>len(todo)*8600000+8*10**9
    body,proj=init()
    for i,n in enumerate(todo,1):
        doc=encode(body,proj,read_one(n)[None]);record={k:v[0] for k,v in doc.items()}
        assert all(torch.isfinite(record[f's{j}']).all() for j in range(3))
        path=DIR/(n+'.pt');tmp=path.with_suffix('.tmp');torch.save(record,tmp);tmp.replace(path)
        if i==1 or i%80==0 or i==len(todo):
            s=dict(cached=len(names)-len(todo)+i,elapsed=round(time.time()-start,2),peak=round(torch.cuda.max_memory_allocated()/1048576),bytes=path.stat().st_size)
            print(s,flush=True);dump(DIR/'progress.json',s)
    assert all((DIR/(n+'.pt')).exists() for n in names);dump(DIR/'complete.json',cfg)

if __name__=='__main__':main()
