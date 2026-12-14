"""Reconstruct CP65 from the original H2 and one saved decoder; verify on Fold 0."""
import argparse
import numpy as np
import torch
from cp22_data import SPLIT, sha
from cp30_views import load
from cp30_h2 import predict
from cp30_data import Data
from cp45_panels import H2, read
from cp65_audit import RUN


def restore(arm, epoch):
    cfg = read(RUN/'config.json')
    assert cfg['init'] == sha(H2/'e19.pt') and cfg['split'] == sha(SPLIT)
    state = torch.load(RUN/f'{arm}-e{epoch}.pt', map_location='cpu', weights_only=True)
    assert state['epoch'] == epoch and state['config'] == cfg
    model, _, _ = load(H2, 'e19')
    model.net.decoder.load_state_dict(state['decoder'], strict=True)
    return model.eval()


def verify(arm, epoch):
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision('high')
    model = restore(arm, epoch)
    data = Data()
    try:
        paths = data.va
        expected = read(RUN/f'{arm}-e{epoch}.json')
        assert set(expected) == set(paths)
        actual = predict(model, data.batches(paths,4,704,1152))
        for n in paths:
            np.testing.assert_allclose(actual[n],expected[n],rtol=0,atol=1e-6,err_msg=n)
        print('PASS',arm,epoch,len(paths),'images',sum(map(len,actual.values())),'predictions')
    finally:
        data.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--arm',choices=['student','control'],default='student')
    p.add_argument('--epoch',type=int,default=3)
    verify(**vars(p.parse_args()))
