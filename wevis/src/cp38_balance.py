"""Balance scene-calibrated original scores against independent detector votes."""
import numpy as np
from cp36_mix import mix
from cp30_fusion import iou


def balance(new,patch,*,move=.65,amount=.38,guard=False,mode='linear',singles=None):
    shifted=mix(new,patch,move=move,rank=0.)
    result={}
    for n,rows in shifted.items():
        # mix with rank zero preserves order (including ties) at normal thresholds.
        p=np.asarray(rows,float).reshape(-1,6);ev=patch[n]
        if not len(p):result[n]=[];continue
        assert np.allclose(p[:,5],[r[5] for r in new[n]],atol=1.e-6,rtol=0.)
        new_score=p[:,5];old=ev[:,4];paired=ev[:,6]>.0
        value=new_score.copy();fraction=np.full(len(p),amount,dtype=float)
        if guard:
            # Increase trust in high-quality prior detections for which the new
            # match is very close, reducing score drift on true positives.
            fraction*=np.clip(.35+old*1.35,0.,1.)*np.clip((ev[:,6]-.50)/.32,0.,1.)
        if mode=='linear':value=(1.-fraction)*value+fraction*old
        elif mode=='power':value=value**(1.-fraction)*np.maximum(old,1.e-7)**fraction
        elif mode=='protected':value+=fraction*np.maximum(0.,old-value)
        else:raise ValueError(mode)
        if singles is None:singles=1.-amount
        value[~paired]=new_score[~paired]*singles
        p[:,5]=value.clip(1.e-6,1.)
        result[n]=sorted(p.tolist(),key=lambda r:-r[5])
    return result
