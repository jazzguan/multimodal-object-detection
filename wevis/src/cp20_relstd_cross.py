"""Frozen CP9 calibration, historical controls and validation-only coordinate probe."""
from pathlib import Path

import numpy as np
from archive_checkpoint import verify_test_zip
from cp16a_replay import CP14, DATA, REG
from cp20_cp18a_3fold import CP18A_DIR, quantize_and_package, run_hard_gates
from cp20_phase45_calibration import power_filter, xclass_suppress
from cp20_relstd import OUT, STAGE, metrics
from cp20_stage0_vlm import BASE
from pool_metrics import bootstrap
from run_cp20_cross import aligned, context, fuse, knots, pack, read_json, save, unpack

RARE = {1:"boat",7:"ball",9:"garbage_can",10:"uav",11:"tricycle"}


def frozen(raw, anchor, fit):
    x=knots(raw,fit)
    y=np.minimum(1.,2.2*knots(anchor,fit))
    if not (np.isfinite([x,y]).all() and np.all(np.diff(x)>0) and np.all(np.diff(y)>=0)):
        raise ValueError("Invalid CP9 knots")
    return x,y


def overlap(a,b):
    x,y,w,h=a[1:5]
    u,v,s,t=b[1:5]
    inter=max(0.,min(x+w/2,u+s/2)-max(x-w/2,u-s/2))*max(0.,min(y+h/2,v+t/2)-max(y-h/2,v-t/2))
    return inter/(w*h+s*t-inter)


def frozen_refine(parts,weights,reference,mass_totals=None,*,trace=None):
    by_class=[[] for _ in range(12)]
    for i,(rr,w) in enumerate(zip(parts,weights)):
        for r in rr:
            if r[5]>0:
                by_class[int(r[0])].append((i,r,w*r[5]))
    out=[]
    for c,votes in enumerate(by_class):
        groups=[]
        for src,r,mass in sorted(votes,key=lambda a:-a[2]):
            high=.70
            match=None
            for j,(row,total,members) in enumerate(groups):
                if src not in members:
                    hit=overlap(r,row)
                    if hit>=high:
                        match,high=j,hit
            if match is None:
                groups.append(([c,*r[1:5]],mass,{src:(r,mass)}))
            else:
                row,total,members=groups[match]
                members[src]=(r,mass)
                row=[c,*[(x*total+y*mass)/(total+mass) for x,y in zip(row[1:5],r[1:5])]]
                groups[match]=(row,total+mass,members)
        for row,total,members in groups:
            adjusted=row
            if len(members)>=2 and len(parts)-1 in members:
                r,m=members[len(parts)-1]
                adjusted=[c,*[(x*total+y*(.5*m))/(total+.5*m) for x,y in zip(row[1:5],r[1:5])]]
            out.append((min(1,total/sum(weights)),row,adjusted,members))
    out.sort(key=lambda a:-a[0])
    old=[[*r,s] for s,r,_,_ in out[:100]]
    np.testing.assert_allclose(np.array(old),np.array(reference),rtol=0,atol=1e-14)
    if trace is not None:
        trace.extend(out)
    if mass_totals is not None:
        for score,_,_,members in out[:100]:
            if round(score,6)>0:
                for src,(_,mass) in members.items():
                    mass_totals[src]+=mass
    return [[*r,ref[5]] for (_,_,r,_),ref in zip(out,reference)]


def merge(vlm, tm, cp, ids, *, pure36=False, refine=False, mass_totals=None):
    if pure36:
        sources=[vlm,power_filter(cp,ids,1.35,.04)]
        weights=(1.8,1.2)
    else:
        sources=[vlm]
        weights=(1.5,.5)
        if tm is not None:
            sources.append(power_filter(tm,ids,1.,.013))
            weights=(1.5,1.,.5)
        sources.append(power_filter(cp,ids,1.4,.05))
    rows,ends,masks=fuse(pack(sources,ids),ids,weights,(1.,)*len(weights),(0.,)*len(weights),
                         .70,1.,return_masks=True)
    pred=unpack((rows,ends),ids)
    if refine or mass_totals is not None:
        for n in ids:
            adjusted=frozen_refine([s[n] for s in sources],weights,pred[n],mass_totals)
            if refine:
                pred[n]=adjusted
    return pred,{n:masks[a:b].tolist() for n,a,b in zip(ids,ends,ends[1:])}


def rare(pred,masks,raw,tm):
    report={}
    for c,label in RARE.items():
        top=sorted(((r[5],n,i,r) for n in sorted(pred) for i,r in enumerate(pred[n]) if r[0]==c),
                   key=lambda t:-t[0])[:15]
        table=[]
        for s,n,i,r in top:
            v,t=(max((b[5] for b in src[n] if b[0]==c and overlap(b,r)>=.5),default=0.) for src in (raw,tm))
            mask=masks[n][i]
            table.append(dict(stem=n,score=s,mask=mask,raw_vlm=v,tm=t,xywh=r[1:5],
                              intruder=mask.bit_count()==1 and v<.01 and t<.10))
        report[label]=table
    return report


def main():
    folds,scenes,sizes,gt=context()
    sets=read_json(BASE/"ablation-doubleblind.json")["stems"]
    ids=sorted(folds)
    test_ids=sorted(sizes["Test1000"])
    db=sets["all_double_blind"]
    subsets={"400":ids,"77":db,"29":sets["unleaked_double_blind"]}
    anchor=read_json(CP14/"calibration-val.json")
    cp9={Path(n).stem:r for n,r in zip(anchor["names"],anchor["cp9"],strict=True)}
    fit=sorted(set(ids)-set(db))
    aq=read_json(BASE/"quantile-audit.json")["val"]
    val_raw=read_json(OUT/"fold0_val400.json")
    test_raw=read_json(OUT/"test1000.json")
    # The shared 323-image fit is identical to Stage 0 on the blind sets.
    # Cross-fit the 400-image diagnostic to withhold each scored scene.
    def calibrate(raw):
        x,y=frozen(raw,cp9,fit)
        np.testing.assert_allclose(y,aq["target"],rtol=0,atol=1e-14)
        per_fold={}
        for f in range(5):
            fit_ids=[n for n in fit if folds[n]!=f]
            group=[n for n in ids if folds[n]==f]
            per_fold.update(aligned(raw,group,*frozen(raw,cp9,fit_ids)))
        return per_fold,aligned(raw,db,x,y),x,y
    raw39=read_json(STAGE/"vlm_v2a_split/fold0_val400.json")
    old=read_json(STAGE/"vlm_v2a_split_cp9/fold0_val400.json")
    base400,base77,x39,y=calibrate(raw39)
    val400,val77,x,y=calibrate(val_raw)
    np.testing.assert_allclose(x39,read_json(STAGE/"vlm_v2a_split/val-400.json")["quantiles"]["val"]["source"])
    older=aligned(read_json(REG/"vlm_cp16a_a1flat/fold0_val.json"),ids,aq["source"],aq["target"])
    tm=read_json(REG/"teammate/fold0_val.json")
    cp=xclass_suppress(read_json(CP18A_DIR/"fold0_val400_top150.json"),ids)[0]
    report={}
    for split,group in subsets.items():
        t=None if split=="400" else tm
        base=read_json(OUT/("400-control.json" if t is None else "blind-control.json"))
        v=read_json(OUT/("400-calibrated.json" if t is None else "blind.json"))
        preds={tag:merge(source,t,cp,group,pure36=tag=="36",refine=tag=="L")[0]
               for tag,source in (("36",older),("40_original",old),("40_stage0_val",base400 if t is None else base77),("40_frozen",base),("K",v),("L",v))}
        draws={}
        m={}
        for tag,p in preds.items():
            same=next((k for k in draws if preds[k]==p),None)
            m[tag]=m[same] if same else metrics(p,gt,sizes["Train2000"])
            draws[tag]=draws[same] if same else np.array(bootstrap(p,gt,scenes,return_draws=True))
        ci={tag:{b:np.percentile(draws[tag]-draws[b],[2.5,97.5]).tolist()
                 for b in ("36","40_original","40_frozen","K") if b!=tag} for tag in ("K","L")}
        report[split]=dict(metrics=m,paired_ci95=ci)
        save(OUT/"cross-validation.json",report)
        print(split,{k:v["map50_95"] for k,v in m.items()},flush=True)
    test39=read_json(STAGE/"vlm_v2a_split/test1000.json")
    oldtest=read_json(STAGE/"vlm_v2a_split_cp9/test1000.json")
    tm=read_json(REG/"teammate/test1000.json")
    cp=xclass_suppress(read_json(CP18A_DIR/"test1000_3fold.json"),test_ids)[0]
    reference=read_json(BASE/"results-summary.json")["audit_vs_cp14b"]["candidate"]
    larger=all(report[s]["metrics"]["L"]["map50_95"]>report[s]["metrics"]["K"]["map50_95"]
               and all(report[s]["metrics"]["L"][k]>=report[s]["metrics"]["K"][k]
                       for k in ("360p","small_ap75","light_ap") if report[s]["metrics"]["K"][k] is not None) for s in subsets)
    candidates=[("40_original",test39,oldtest),("40_frozen",test39,aligned(test39,test_ids,x39,y)),
                ("K",test_raw,aligned(test_raw,test_ids,x,y))]
    if larger: candidates.append(("L",test_raw,candidates[-1][2]))
    audits={}
    for tag,raw,cal in candidates:
        mass_totals=np.zeros(3)
        p,masks=merge(cal,tm,cp,test_ids,refine=tag=="L",mass_totals=mass_totals)
        folder=(OUT/("diagnostic-"+tag)).resolve()
        rep,rows=quantize_and_package(folder,p,sizes["Test1000"],reference)
        verify_test_zip(folder/"results.zip",DATA/"Test1000/visible")
        g=run_hard_gates(str(folder),rows,raw,cal,tm,cp,rep)
        rare_report=rare(p,masks,raw,tm)
        score_quantiles = lambda source: np.quantile([r[5] for n in test_ids for r in source[n]], [.5,.9]).tolist()
        audits[tag]=dict(total_mass_by_source=mass_totals.tolist(),total_vlm_share=mass_totals[0]/mass_totals.sum(),
            raw_vlm_q50_q90=score_quantiles(raw),mapped_vlm_q50_q90=score_quantiles(cal),
            zip_bytes=rep["zip_bytes"],sha256=rep["zip_sha256"],mean_boxes=g["mean_boxes"],
            q50=g["q50"],q90=rep["stats"]["test1000_quantiles"]["q90"],vlm_mass=g["vlm_both_mass_share"],
            rank_ratio=g["vd_ratio"],gates=g["gates_pass"],rare=rare_report,alerts=g["alerts"])
        save(OUT/"cross-test.json",audits)
    save(OUT/"calibration.json",dict(fit_ids=fit,source=x.tolist(),target=y.tolist(),
        control_source=x39.tolist(),historical=read_json(STAGE/"vlm_v2a_split/val-400.json")["quantiles"],
        refine_validation_passed=larger))


if __name__=="__main__":
    main()
