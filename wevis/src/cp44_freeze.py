"""Freeze the validation recipe before inference. Never estimate any statistics on test."""
from cp22_data import BUILD,ROOT,WV,SPLIT,sha,dump,split
import json

NAME='CP44-Scene-56941'
DEST=BUILD/NAME
read=lambda p:json.loads(p.read_text(encoding='utf8'))
SRC=['cp40_background','cp40_features','cp40_local','cp41_index','cp41_match','cp43_keypoints','cp43_scene','cp43_fuse','cp44_specialists']


def freeze():
    valid={t:read(BUILD/f'cp44/{t}.json') for t in ('two400','three53')}
    assert all(v['delta']['map50_95']>0 and v['delta']['weight']>0 for v in valid.values())
    spec=dict(name=NAME,lookup='fit1600',split=sha(SPLIT),baseline=read(WV/'release/recipe.json')['outputs']['47']['txt_sha256'],
              sources={k:sha(WV/f'src/{k}.py') for k in SRC},uav=sha(BUILD/'cp40/local-v1/f0.pt'),vision=sha(ROOT/'work/external/wevis-one-2b/model.safetensors'),
              bank=sha(BUILD/'cp41/train.npz'),settings=dict(sign=True,light=True,uav=True,score=True,add=True),validation=valid)
    path=DEST/'decision.json'
    if path.is_file():assert read(path)==spec
    else:dump(path,spec)
    print('Locked',NAME,sha(path),flush=True)
    return spec

if __name__=='__main__':freeze()
