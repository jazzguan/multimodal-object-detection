"""How many misses are unique to each new detector? Diagnostic only, no fitting."""
import argparse
import numpy as np
from cp45_panels import BUILD, DEST, read, truth
from cp55_route import transfer
from cp51_eval import cover


def audit(epoch):
    root=BUILD/'cp63-pair-f0-v1'
    g=truth();p=read(BUILD/'fold0/two400.json');ref=transfer(p,read(DEST/'cp37-two400.json'))
    conv,swin=[read(root/f'{k}-e{epoch}.json') for k in ('conv','swin')]
    assert set(conv)==set(swin)==set(ref)==set(g)
    print('Epoch',epoch,'IoU = 50 / 75 / 90 / 95')
    for k in [100,10]:
        miss=~cover(ref,g)
        a,b=[cover({n:r[:k] for n,r in v.items()},g)&miss for v in (conv,swin)]
        print('top',k,'missed by CP55',miss.sum(0),'conv only',(a&~b).sum(0),'both',(a&b).sum(0),'swin only',(b&~a).sum(0),'union',(a|b).sum(0))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('epoch',type=int);audit(p.parse_args().epoch)
