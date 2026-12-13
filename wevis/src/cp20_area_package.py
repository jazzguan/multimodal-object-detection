"""Build reproducible score-only ZIPs from exact archived TXT values; trace rare leaders."""
import argparse
from collections import Counter
from hashlib import sha256
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

from archive_checkpoint import verify_test_zip
from cp20_area_rerank import rerank_area
from cp20_area_validate import ARCH, OUT
from cp20_cp18a_3fold import quantize_and_package
from cp20_relstd import BASE as ATOM_CONTROL, Replay
from cp20_relstd_cross import BASE, CP18A_DIR, RARE, REG, STAGE, merge, overlap, xclass_suppress
from cp20_relstd_vlm_audit import trace
from run_cp20_cross import DATA, context, read_json, save

PACKAGES = {"cp20j": ("93c623c/cp20h", .20), "cp20k": ("22f5cf6/cp20i", .05)}


def parse(archive):
    return {name[:-4]: [[int(fields[0]), *map(float, fields[1:])] for line in archive.read(name).splitlines()
                         if (fields := line.split())] for name in archive.namelist()}


def payload(rows):
    return "\n".join(" ".join([str(int(r[0])), *(f"{v:.6f}" for v in r[1:])]) for r in rows).encode()


def quantiles(pred):
    scores = [r[5] for rr in pred.values() for r in rr]
    return dict(boxes=len(scores), mean_boxes=len(scores)/len(pred), min_score=min(scores), max_score=max(scores),
                **dict(zip(("q50","q90","q99"), np.quantile(scores,[.5,.9,.99]).tolist())))


def leaders(pred, cls):
    rows = [(n,i,r) for n in sorted(pred) for i,r in enumerate(pred[n]) if r[0]==cls]
    return sorted(rows, key=lambda item: -item[2][5])[:15]


def package(tag):
    control, alpha = PACKAGES[tag]
    source = ARCH/("feat-cp20-final-ensemble-"+control)/"results.zip"
    folder = OUT/tag
    folder.mkdir(parents=True, exist_ok=True)
    _, _, sizes, _ = context()
    sizes = sizes["Test1000"]
    ids = sorted(sizes)
    vlm = read_json(STAGE/"vlm_v2a_split/test1000.json")
    if tag == "cp20j":
        raw = vlm
        replay = Replay("test",sizes)
    else:
        tm = read_json(REG/"teammate/test1000.json")
        cp = xclass_suppress(read_json(CP18A_DIR/"test1000_3fold.json"), ids)[0]
        raw, masks = merge(read_json(STAGE/"vlm_v2a_split_cp9/test1000.json"), tm, cp, ids)
    identity = (folder/"identity").resolve()
    quantize_and_package(identity, rerank_area(raw, 0), sizes, read_json(BASE/"results-summary.json")["audit_vs_cp14b"]["candidate"])
    with ZipFile(source) as archive, ZipFile(identity/"results.zip") as rebuilt:
        assert set(archive.namelist()) == set(rebuilt.namelist())
        assert all(archive.read(n) == rebuilt.read(n) for n in archive.namelist())
        baseline = parse(archive)
        assert all(payload(v) == archive.read(n+".txt") for n,v in rerank_area(baseline, 0).items())
    # Work on the published boxes and confidences, including their original six-decimal quantization.
    candidate = rerank_area(baseline, alpha)
    path = folder/"results.zip"
    with ZipFile(path, "w") as archive:
        for n in ids:
            archive.writestr(ZipInfo(n+".txt"), payload(candidate[n]), compress_type=ZIP_DEFLATED, compresslevel=9)
    verify_test_zip(path, DATA/"Test1000/visible")
    with ZipFile(path) as archive:
        after = parse(archive)
    reference_index = {}
    for n in ids:
        assert len(raw[n]) == len(baseline[n]) == len(after[n])
        assert Counter(tuple(r[:5]) for r in after[n]) == Counter(tuple(r[:5]) for r in baseline[n])
        assert all(0 < r[5] <= 1 for r in after[n])
        order = sorted(range(len(baseline[n])), key=lambda i: -reranked_score(baseline[n][i], alpha))
        reference_index[n] = order
        for r,i in zip(after[n],order,strict=True):
            ref = baseline[n][i]
            assert r[:5] == ref[:5] and r[5] == round(reranked_score(ref,alpha),6) and r[5] <= ref[5]
    tables = {}
    abnormal = 0
    for c,label in RARE.items():
        old = leaders(baseline,c)
        new = leaders(after,c)
        ranks = {(n,i):rank for rank,(n,i,_) in enumerate(old,1)}
        new_ranks = {(n,reference_index[n][i]):rank for rank,(n,i,_) in enumerate(new,1)}
        table = []
        for n,i in dict.fromkeys([*new_ranks,*ranks]):
            before = baseline[n][i]
            evidence = {}
            if tag == "cp20j":
                actual, support = trace(replay,n,ATOM_CONTROL,1.)[i]
                np.testing.assert_allclose(actual,raw[n][i],rtol=0,atol=1e-12)
                suspicious = len(support)==1
            else:
                support = [s for bit,s in enumerate(("vlm","tm","cp18a")) if masks[n][i] & (1<<bit)]
                for name, source_rows in (("vlm",vlm[n]), ("tm",tm[n]), ("cp18a",cp[n])):
                    evidence[name] = max((b[5] for b in source_rows if b[0]==c and overlap(before,b)>=.5),default=0.)
                suspicious = len(support)==1 and evidence["vlm"]<.01 and evidence["tm"]<.10
            entered = (n,i) not in ranks
            abnormal += int(entered and suspicious)
            table.append(dict(stem=n,baseline_index=i,xywh=before[1:5],before=before[5],
                              after=round(reranked_score(before,alpha),6),old_rank=ranks.get((n,i)),
                              new_rank=new_ranks.get((n,i)),sources=support,raw_support=evidence,new_single=entered and suspicious))
        tables[label] = table
    save(folder/"audit.json", dict(tag=tag,alpha=alpha,baseline=str(source),identity_txt=1000,rare=tables,
         new_single=abnormal,before=quantiles(baseline),after=quantiles(after),bytes=path.stat().st_size,
         sha256=sha256(path.read_bytes()).hexdigest(),size_pass=path.stat().st_size<=838860))


def reranked_score(row,alpha):
    return rerank_area({"row":[row]},alpha)["row"][0][5]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", choices=PACKAGES)
    package(parser.parse_args().tag)
