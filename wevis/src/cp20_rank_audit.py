"""Local-only diagnostics. Never archive or upload from this script."""

from hashlib import sha256
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from archive_checkpoint import verify_test_zip
from cp20_area_package import ARCH, DATA, RARE, leaders, parse, payload
from cp20_rankcoord import consensus, mutual
from cp20_relstd_cross import overlap
from cp20_ranktransfer import OUT, REG, area, project, raw_vlm, read_json, read_trace, save, transfer


def audit(folder, pred, index, refs, trace, raw, tm):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "results.zip"
    with ZipFile(path, "w") as z:
        for n in sorted(pred):
            z.writestr(
                ZipInfo(n + ".txt"), payload(pred[n]), compress_type=ZIP_DEFLATED, compresslevel=9
            )
    verify_test_zip(path, DATA / "Test1000/visible")
    with ZipFile(path) as z:
        after = parse(z)
    assert all(0 < r[5] < 0.999999 for rows in after.values() for r in rows)
    tables = {}
    for c, label in RARE.items():
        old = {
            key: {(n, idx[n][i]): rank for rank, (n, i, _) in enumerate(leaders(p, c), 1)}
            for key, (p, idx) in refs.items()
        }
        table = []
        for rank, (n, j, r) in enumerate(leaders(after, c), 1):
            i = index[n][j]
            g = trace[n][i]
            support = list(g["sources"])
            v, t = [
                max((b[5] for b in src[n] if b[0] == c and overlap(r, b) >= 0.5), default=0.0)
                for src in (raw, tm)
            ]
            suspect = len(support) == 1 and v < 0.01 and t < 0.10
            table.append(
                dict(
                    stem=n,
                    cluster=i,
                    rank=rank,
                    xywh=r[1:5],
                    score=r[5],
                    support=support,
                    old40=old["40"].get((n, i)),
                    old41=old["41"].get((n, i)),
                    raw_vlm=v,
                    tm=t,
                    suspect=suspect,
                )
            )
        assert len(table) == 15
        tables[label] = table
    checks = {
        key: sum(r["suspect"] and r["old" + key] is None for t in tables.values() for r in t)
        for key in refs
    }
    report = dict(
        rare=tables,
        new_suspect=checks,
        bytes=path.stat().st_size,
        sha256=sha256(path.read_bytes()).hexdigest(),
        size_pass=path.stat().st_size <= 838860,
        crc=True,
        files=len(after),
        max_score=max(r[5] for rows in after.values() for r in rows),
    )
    save(folder / "audit.json", report)
    print(folder, report["bytes"], report["sha256"], checks)


def main():
    trace = read_trace("test")
    with ZipFile(OUT / "identity/results.zip") as z:
        base = parse(z)
    with ZipFile(ARCH / "feat-cp20-final-ensemble-2a101f8/cp20k/results.zip") as z:
        anchor = parse(z)
    ids = sorted(base)
    orig = {n: list(range(len(base[n]))) for n in ids}
    order = {n: sorted(orig[n], key=lambda i: -base[n][i][5] * area(base[n][i], 0.05)) for n in ids}
    refs = {"40": (base, orig), "41": (anchor, order)}
    raw = raw_vlm("39", True)
    tm = read_json(REG / "teammate/test1000.json")
    u = {n: [[*r[:5], r[5] * area(r, 0.2)] for r in raw[n]] for n in ids}
    for dest, lam in ((OUT, 0.75), (OUT / "refit", 1.0)):
        mapped = project(u, ids, read_json(dest / "frozen-32.json"))
        index = {}
        p = transfer(trace, mapped, "A1", lam, True, order=index)
        for n in ids:
            assert sorted(index[n]) == orig[n]
            p[n] = [[*base[n][i][:5], r[5]] for i, r in zip(index[n], p[n], strict=True)]
        audit(dest / f"A1-32-{lam}", p, index, refs, trace, raw, tm)
    for label, fn, eta in (("B1", consensus, 0.5), ("B2", mutual, 0.25)):
        pred = {}
        for n in ids:
            targets = fn(trace[n])
            rows = []
            for i, r in zip(order[n], anchor[n], strict=True):
                assert r[:5] == base[n][i][:5]
                if i in targets:
                    v = trace[n][i]["sources"]["vlm"]
                    box = [(1 - eta) * x + eta * y for x, y in zip(v[1:5], targets[i], strict=True)]
                    r = [r[0], *box, r[5]]
                rows.append(r)
            assert [r[5] for r in rows] == [r[5] for r in anchor[n]]
            pred[n] = rows
        audit(OUT / f"{label}-{eta}", pred, order, refs, trace, raw, tm)


if __name__ == "__main__":
    main()
