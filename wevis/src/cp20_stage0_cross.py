"""Evaluate the pre-specified Stage 0 candidates. Test predictions are used only for audits."""
import csv
from archive_checkpoint import verify_test_zip
from cp20_cp18a_3fold import CP18A_DIR, quantize_and_package, run_hard_gates
from cp20_phase45_calibration import power_filter, xclass_suppress, iou_xywh
from cp20_stage0_vlm import ROOT, BASE
from run_cp20_cross import pack, fuse, unpack, map_on, context, REG, DATA, read_json, save

RARE = {1: "boat", 7: "ball", 11: "tricycle"}
WEIGHTS = (1.5, 1., .5)
COORDS = (1., 1.5, 2.5)
MASKS = {"A": None, "B": (1., 1., .60, 1., .50, 1., 1., 1.)}


def ghosts(source, cut):
    count = 0
    for rows in source.values():
        cars = [r for r in rows if r[0] == 6 and r[5] >= .15]
        count += sum(any(r[5] < .75*c[5] and iou_xywh(r,c) >= .95 for c in cars)
                     for r in rows if r[0] == 11 and r[5] >= cut)
    return count


def three(vlm, tm, cp, ids, mask, cut):
    sources = (vlm, power_filter(tm,ids,cut=.013), power_filter(cp,ids,dp=1.4,cut=cut))
    rows, ends, masks = fuse(pack(sources,ids),ids,WEIGHTS,COORDS,(0,0,0),.70,1.,mask,return_masks=True)
    return unpack((rows,ends),ids), {n:masks[a:b] for n,a,b in zip(ids,ends,ends[1:])}


def rare_tables(rows, masks, raw, tm):
    tables = {}
    for c, name in RARE.items():
        candidates = sorted(((r[5],n,r,int(m)) for n in sorted(rows)
                             for r,m in zip(rows[n],masks[n],strict=True) if r[0]==c),
                            key=lambda t:-t[0])[:15]
        table = []
        for score,n,r,m in candidates:
            sv,st = (max((b[5] for b in src[n] if b[0]==c and iou_xywh(r,b)>=.5),default=0.)
                     for src in (raw,tm))
            table.append(dict(rank=len(table)+1,stem=n,score=score,mask=m,
                              intruder=(sv<.01 and st<.10),raw_vlm=sv,raw_tm=st,xywh=r[1:5]))
        tables[name] = table
    return tables


def main():
    folds, _, sizes, gt = context()
    ids = sorted(folds)
    tests = sorted(sizes["Test1000"])
    sets = read_json(BASE/"ablation-doubleblind.json")["stems"]
    db = sets["all_double_blind"]
    def scores(pred):
        return {k:map_on(pred,gt,sets[k])["map50_95"]
                for k in ("unleaked_double_blind","all_double_blind")}
    selected = read_json(ROOT/"vlm-selection.json")["selected"]
    vlm, vt = (read_json(ROOT/(selected+"_cp9")/s) for s in ("fold0_val400.json","test1000.json"))
    raw = read_json(ROOT/selected/"test1000.json")
    tm, tt = (read_json(REG/"teammate"/s) for s in ("fold0_val.json","test1000.json"))
    cp, ct = (read_json(CP18A_DIR/s) for s in ("fold0_val400_top150.json","test1000_3fold.json"))
    policies = {"cached":(cp,ct),"extra":(xclass_suppress(cp,ids)[0],xclass_suppress(ct,tests)[0])}
    xc = {}
    for name,(v,t) in policies.items():
        pred,_ = three(vlm,tm,v,db,None,.05)
        xc[name] = dict(scores=scores(pred),ghosts_val=ghosts(v,.05),ghosts_test=ghosts(t,.05))
    policy = "cached" if not (xc["cached"]["ghosts_val"] or xc["cached"]["ghosts_test"]) else "extra"
    cp, ct = policies[policy]
    save(ROOT/"xclass.json",dict(selected=policy,comparison=xc))
    # Reuse the #36 two-way recipe, varying only its coordinate multipliers.
    cp2 = power_filter(cp,ids,dp=1.35,cut=.04)
    inputs = pack((vlm,cp2),ids)
    two = {}
    for name,coords in (("flat",(1,1)),("decoupled",(1,2.5))):
        pred = unpack(fuse(inputs,ids,(1.8,1.2),coords,(0,0),.70,1.),ids)
        two[name] = map_on(pred,gt,ids)["map50_95"]
    save(ROOT/"two-way.json",two)
    ref = read_json(BASE/"results-summary.json")["audit_vs_cp14b"]["candidate"]
    for name, mask in MASKS.items():
        folder = (ROOT/("cp20g-"+name)).resolve()
        cut = .05
        def package():
            pred,masks = three(vt,tt,ct,tests,mask,cut)
            rep,rows = quantize_and_package(folder,pred,sizes["Test1000"],ref)
            masks = {n:[m for m,r in zip(masks[n],pred[n],strict=True) if round(r[5],6)>0] for n in tests}
            return rep,rows,masks
        rep, rows, masks = package()
        if .80*2**20 < rep["zip_bytes"] <= .82*2**20:
            cut = .055
            rep, rows, masks = package()
        verify_test_zip(folder/"results.zip",DATA/"Test1000/visible")
        pred,_ = three(vlm,tm,cp,db,mask,cut)
        metrics = scores(pred)
        cp_cut = power_filter(ct,tests,cut=cut)
        g = run_hard_gates(str(folder),rows,raw,vt,tt,cp_cut,rep)
        tables = rare_tables(rows,masks,raw,tt)
        with (folder/"rare-top15.csv").open("w",newline="",encoding="utf8") as stream:
            writer = csv.DictWriter(stream,fieldnames=["class","rank","stem","score","mask","raw_vlm","raw_tm","intruder","xywh"])
            writer.writeheader()
            for label, table in tables.items():
                writer.writerows({"class":label,**r} for r in table)
        gates = dict(audit_size=rep["versus_anchor"]["passed"] and rep["zip_bytes"]<=.8*2**20,
                     separation=g["gates_pass"]["g2_rank_ratio"],
                     intruders=g["gates_pass"]["g3_topk_rare"] and not any(g["rare_intruders"].values()),
                     mass=g["gates_pass"]["g4_vlm_mass"],
                     top15=all(not r["intruder"] for t in tables.values() for r in t),
                     validation=metrics["unleaked_double_blind"]>.62225 and metrics["all_double_blind"]>.61028
                     and two["decoupled"]>max(.55615,two["flat"]))
        result=dict(double_blind_val={k:dict(images=len(sets[k]),fused_map=v) for k,v in metrics.items()},
                    recipe=dict(vlm=selected,weights=WEIGHTS,coord=COORDS,mask=mask,cut=cut,xclass=policy),
                    two_way=two,gates=gates,rare_top15=tables,audit=g,
                    zip_bytes=rep["zip_bytes"],sha256=rep["zip_sha256"])
        save(folder/"results-summary.json",result)
        print(name,metrics,two,gates,rep["zip_bytes"],flush=True)


if __name__ == "__main__":
    main()
