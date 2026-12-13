"""Exclude every scene represented by the 77 double-blind images."""
from pathlib import Path
import numpy as np
from cp16a_replay import CP14
from cp20_relstd import GRID, OUT, Replay, quick_map
from cp20_relstd_cross import frozen
from cp20_stage0_vlm import BASE
from run_cp20_cross import aligned, context, read_json, save


def main():
    folds,scenes,sizes,gt=context()
    db=read_json(BASE/"ablation-doubleblind.json")["stems"]["all_double_blind"]
    blind_scenes={scenes[n] for n in db}
    eligible=sorted(n for n in folds if scenes[n] not in blind_scenes)
    anchor=read_json(CP14/"calibration-val.json")
    cp9={Path(n).stem:r for n,r in zip(anchor["names"],anchor["cp9"],strict=True)}
    replay=Replay("val",sizes["Train2000"])
    choices=[]
    blind={}
    control={}
    honest400={}
    ctrl400={}
    selected=read_json(OUT/"selection.json")["choices"]
    for outer in range(5):
        fit=[n for n in eligible if folds[n]!=outer]
        group=[n for n in db if folds[n]==outer]
        hold=[n for n in sorted(folds) if folds[n]==outer]
        # Use the same frozen outer recipe and selected transform on both sides of calibration.
        config=selected[outer]["config"]
        scale=selected[outer]["divisor"]
        for pack,dest in ((config,honest400),(GRID[0],ctrl400)):
            raw=replay.predict(fit+hold,outer,pack,scale if pack==config else 1.)
            dest.update(aligned(raw,hold,*frozen(raw,cp9,fit)))
        scores=[]
        for config in GRID:
            inner=[]
            for i in range(5):
                if i==outer: continue
                training=[n for n in fit if folds[n]!=i]
                scoring=[n for n in fit if folds[n]==i]
                scale = replay.training_divisor(config, training)
                inner.append(quick_map(replay.predict(scoring,outer,config,scale),gt))
            scores.append(inner)
        config=GRID[int(np.argmax(np.mean(scores,axis=1)))]
        scale=replay.training_divisor(config,fit)
        for cfg,dest in ((config,blind),(GRID[0],control)):
            raw=replay.predict(fit+group,outer,cfg,scale if cfg==config else 1.)
            x,y=frozen(raw,cp9,fit)
            dest.update(aligned(raw,group,x,y))
        choices.append(dict(fit=fit,config=config,scale=scale,inner_scores=scores))
    save(OUT/"blind-fit.json",dict(choices=choices,eligible=eligible))
    for name,p in (("blind",blind),("blind-control",control),("400-calibrated",honest400),("400-control",ctrl400)):
        save(OUT/(name+".json"),p)


if __name__=="__main__":
    main()
