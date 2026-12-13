"""Nested CP20 greedy selection on the original CP14a scene partition (CPU)."""
import ctypes
from run_cp20_cross import library
from functools import lru_cache
from types import SimpleNamespace
from pathlib import Path
import numpy as np

STUDY=Path("runs/cp16a-study")
OPT=SimpleNamespace(align=False,iou_thr=.65,w_vlm=1.,w_det=1.,box_det_mult=1.)

class FastScores:
    def __init__(self, keys, val, meta, names, sizes, targets, folds, historical=False, limit=.005, protect=False):
        self.keys=keys
        self.recipe=(int(historical),limit,int(protect))
        self.dll=library()
        self.fn=self.dll.score
        ptr=np.ctypeslib.ndpointer
        d=ptr(dtype=np.float64,flags="C_CONTIGUOUS")
        i=ptr(dtype=np.int32,flags="C_CONTIGUOUS")
        self.fn.argtypes=[ctypes.c_int,ctypes.c_int,d,i,d,i,i,i,i,d,i,d,ctypes.c_int,ctypes.c_double,ctypes.c_int]
        self.fn.restype=None
        offsets=[0]
        rows=[]
        for n in names:
            for k in keys:
                rows.extend(val[k][n])
                offsets.append(len(rows))
        gt=[[*r,0.] for n in names for r in targets[n]]
        self.args=(len(names),len(keys),np.array(rows,dtype=float),np.int32(offsets))
        self.tail=(np.int32([meta[k]["area_gate_norm"] is not None for k in keys]),
                   np.int32([meta[k]["skip_lowres"] for k in keys]), np.int32([sizes[n][0]<=700 for n in names]),
                   np.int32([folds[n] for n in names]),np.array(gt),np.int32(np.cumsum([0]+[len(targets[n]) for n in names])))
    @lru_cache(None)
    def get(self,config):
        weights=dict(config)
        out=np.zeros(5)
        self.fn(*self.args,np.array([weights.get(k,0.) for k in self.keys]),*self.tail,out,*self.recipe)
        return out
