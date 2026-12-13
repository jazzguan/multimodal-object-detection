"""Apply the locked validation choices once and verify serialized predictions."""
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
from hashlib import sha256

from archive_checkpoint import verify_test_zip
from cp20_area_package import parse, payload, quantiles, leaders
from cp20_cp18a_3fold import quantize_and_package, run_hard_gates
from cp20_cp21a import OUT, Pool, checked, context, REG, read_json, save, aligned, cp_input, rerank_area
from cp20_cp21a_validate import cross, DET
from cp20_vlmleg_audit import source_ranks, ARCHIVE
from run_cp20_cross import DATA
from import_module import stats
from eval_module_pool import audit


def qualifies(report,k):
    return all(report[t][k]["metrics"]["map50_95"] > report[t]["s"]["metrics"]["map50_95"]
               for t in ("400","77","29"))


def package(key,sizes,raw,atoms,leg,tm,cp, *, folder=None, anchor=None, recipe=None):
    pure = key=="r"
    folder = (folder or OUT/("cp20"+key)).resolve()
    ids = sorted(sizes)
    control = "cp20j" if pure else "cp20k"
    with ZipFile(anchor or ARCHIVE/"feat-cp20-final-ensemble-2a101f8"/control/"results.zip") as z:
        before = parse(z)
    if pure:
        pred = raw
        masks = {n:[1]*len(raw[n]) for n in ids}
    else:
        pred,masks = cross(leg,tm,cp,ids,DET[key])
    ref = stats(before,sizes)
    _,base = quantize_and_package(folder/"pre",pred,sizes,ref)
    alpha = .2 if pure else .05
    index = {}
    for n in ids:
        assert len(base[n])==len(pred[n])==len(masks[n])
        index[n] = sorted(range(len(base[n])),key=lambda i:
                          -rerank_area({n:[base[n][i]]},alpha)[n][0][5])
        masks[n] = [masks[n][i] for i in index[n]]
    path = folder/"results.zip"
    after = rerank_area(base,alpha)
    with ZipFile(path,"w") as z:
        for n in ids:
            z.writestr(ZipInfo(n+".txt"),payload(after[n]),compress_type=ZIP_DEFLATED,compresslevel=9)
    verify_test_zip(path,DATA/"Test1000/visible")
    with ZipFile(path) as z:
        rows = parse(z)
    assert all(len(rows[n])==len(pred[n]) and min((r[5] for r in rows[n]),default=1)>0 for n in ids)
    summary = stats(rows,sizes)
    size = path.stat().st_size
    drift = audit(summary,ref)
    dist = quantiles(rows)
    report = dict(stats=summary,versus_anchor=drift,zip_bytes=size,zip_mib=size/2**20,mean_boxes=dist["mean_boxes"])
    hard = {}
    if not pure:
        dp,cut,w = DET[key]
        hard = run_hard_gates(str(folder),rows,raw,leg,tm,cp,report,w_cp=w,dp_cp=dp)
    tables = source_ranks(before,rows,masks,["vlm","tm","cp18a"],dict(vlm=raw,tm=tm,cp18a=cp))
    for c,label in ((1,"boat"),(7,"ball"),(9,"garbage_can"),(10,"uav"),(11,"tricycle")):
        for (n,i,r),item in zip(leaders(rows,c),tables[label],strict=True):
            if pure:
                item["source"] = atoms[n][index[n][i]]
                item["unsupported_single"] = item["entered"] and len(item["source"])==1
                item.pop("vlm_only_entry")
    bad = [x for t in tables.values() for x in t if x["unsupported_single"]]
    gates = dict(format_crc=True,size=size<=838860,distribution=drift["passed"],
                 rank=pure or hard["gates_pass"]["g2_rank_ratio"],
                 rare=not bad and (pure or hard["gates_pass"]["g3_topk_rare"]),
                 mass=pure or hard["gates_pass"]["g4_vlm_mass"])
    result = dict(key=key,bytes=size,sha256=sha256(path.read_bytes()).hexdigest(),alpha=alpha,
                  det=DET.get(key),stats=dist,drift=drift,hard=hard,rare=tables,gates=gates,
                  unsupported=bad,head_lost=0,rank_mass_applicable=not pure)
    if recipe is not None:
        result["recipe"] = recipe
    else:
        result.update(validation=read_json(OUT/"validation.json"),
                  calibration=None if pure else read_json(OUT/"calibration.json"),
                  selection=read_json(OUT/"selection.json"),grid=read_json(OUT/"grid.json"),
                  blind=read_json(OUT/"blind.json"))
    save(folder/"audit.json",result)
    if key.startswith("t") and not all(gates.values()):
        path.unlink()
        (folder/"pre"/"results.zip").unlink()
    print(key,size,dist,gates,[(x["rank"],x["stem"]) for x in bad],flush=True)
    return result


def main():
    sizes = context()[2]["Test1000"]
    ids = sorted(sizes)
    pool = Pool(sizes,checked("test1000",ids),True)
    raw,atoms = pool.predict(ids,5,read_json(OUT/"selection.json")["point"])
    xy = read_json(OUT/"calibration.json")["knots"]["s"]
    leg = aligned(raw,ids,xy["source"],xy["target"])
    tm,cp = read_json(REG/"teammate/test1000.json"),cp_input(ids,True)
    for key in ("r","s","t65","t80"):
        if key in ("r","s") or qualifies(read_json(OUT/"validation.json"),key):
            package(key,sizes,raw,atoms,leg,tm,cp)


if __name__=="__main__":
    main()
