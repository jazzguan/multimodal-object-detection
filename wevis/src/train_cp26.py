"""Fit a second, finer spatial expert for CP25-style precision heads.

Use a shift shared across both sides, per-side noise and an extra scale error.
The mix is heavy tailed. All samples come from the 1600-image training fold.
"""
import numpy as np
from cp25_precise import Precise, PreciseSamples, corners, center
from cp23_verifier import PRETRAINED_SHA
import train_cp22 as train


class ScaledProposals(PreciseSamples):
    def perturb(self,ids,rng,*,sigma=1.):
        b=self.targets[ids].copy()
        gt=corners(b[:,2:6]);wh=b[:,4:6]
        px=(wh*self.sizes[b[:,0].astype(int)]).clip(3.)
        # A few difficult boxes, but retain a tight component near the true border.
        level=rng.lognormal(-.03,.67,(len(ids),1)).clip(.24,3.2)
        std=(.011+2.9/(px+12)).clip(.015,.12)*level*sigma
        shift=rng.normal(size=wh.shape);size=rng.normal(size=wh.shape)
        err=.6*np.tile(shift,(1,2))+.4*np.c_[-size,size]+.69*rng.normal(size=gt.shape)
        trial=gt+np.tile(wh,(1,2))*(np.tile(std,(1,2))*err).clip(-.235,.235)
        # Keep normally clipped sides; penalise errors in all four coordinates.
        trial=trial.clip(0,1)
        b[:,2:6]=center(trial)
        return b,(gt-trial)/np.tile(b[:,4:6],(1,2)),gt


if __name__=='__main__':
    a=train.parse()
    if a.side!=256 or not a.name.startswith('scaled26-') or a.rgb:
        raise ValueError('Use --side 256 --name scaled26-...')
    a.architecture='precise25';a.noise_model='scaled26';a.encoder_sha=PRETRAINED_SHA
    train.components=lambda _: (Precise,ScaledProposals)
    (train.smoke if a.smoke else train.train)(a)
