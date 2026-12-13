"""CP21b regressions and optional local release integration checks."""
import numpy as np
import pytest

import cp20_cp21b as study
import cp20_cp21b_package as release
from cp20_cp21a import CP
from cp20_cp21b_report import errors
from pool_metrics import bootstrap


def test_grid_and_nested_alpha():
    assert len(set(study.GRID)) == 25
    scores = [[.5, .4, .3], [.4, .3, .6]]
    assert study.select(scores) == (0, 0)
    assert study.select(scores, True) == (1, 2)


@pytest.mark.parametrize("bad", [{"wrong": []}, {"n": [[4, .5, .5, 0., .1, .2]]}])
def test_reverse_validation(monkeypatch, bad):
    monkeypatch.setattr(study, "checked", lambda *_: {})
    monkeypatch.setattr(study, "read_json", lambda p: bad if p.stem == "reverse" else {"n": []})
    with pytest.raises(ValueError, match="reverse"):
        study.inputs("val400", ["n"])


def test_split_loo_and_pruning():
    p = study.Pool.__new__(study.Pool)
    p.sizes = {"n": (640, 360)}
    p.recipes = [(dict.fromkeys(study.DROP, 1.), .005, False)]
    keys = (*CP, "highres", "mirror", *study.DROP, *("b_"+v for v in study.VIEWS))
    p.rows = {k: {"n": []} for k in keys}
    p.rows["b_reverse"]["n"] = [[1, .5, .5, .2, .2, .6], [2, .5, .5, .03, .03, .6]]
    q, src = study.predict(p, ["n"], 0, (1.5, .5), True)
    assert src["n"] == [["b_reverse"], ["b_reverse"]]
    assert [r[5] for r in q["n"]] == pytest.approx([.9/10.5, .3/5.5])
    assert study.predict(p, ["n"], 0, (1.5, .5), views=study.VIEWS[:2])[0]["n"] == []
    assert study.predict(p, ["n"], 0, (1.5, .5))[0]["n"][1][5] < q["n"][1][5]


def test_scene_draws_and_error_bins():
    gt = {k: np.array([[i, .5, .5, .1, .1]]) for i, k in enumerate("abc")}
    pred = {k: [[*v[0], .6]] for k, v in gt.items()}
    pred["b"][0][1] = .52
    pred["c"] = []
    scenes = dict(a=0, b=0, c=1)
    d = bootstrap(pred, gt, scenes, 20, per_class=True)
    np.testing.assert_allclose(np.nanmean(d, axis=1), bootstrap(pred, gt, scenes, 20, return_draws=True))
    assert errors(pred, gt, dict.fromkeys(gt, (100, 100)))["small"] == [1, 1, 1]


def test_package_frozen_and_veto(monkeypatch):
    sizes = {str(i): (640, 360) for i in range(1000)}
    recipe = dict(point=[1.5, .5], prune=False, vlm_alpha=.2, cross_alpha=.05,
                  calibration=dict(source=[.1, .9], target=[.2, .8]))
    monkeypatch.setattr(release, "Pool", lambda *_: None)
    monkeypatch.setattr(release, "inputs", lambda *_: None)
    monkeypatch.setattr(release, "read_json", lambda *_: {})
    monkeypatch.setattr(release, "cp_input", lambda *_: {})
    raw = dict.fromkeys(sizes, [[1, .5, .5, .1, .1, .1]])
    monkeypatch.setattr(release, "predict", lambda *_: (raw, {}))
    seen = []

    def capture(key, sizes, raw, atoms, leg, tm, cp, **kw):
        assert leg["1"][0][-1] == .2
        seen.append(key)
        return {"gates": {"rank": key == "r"}}

    monkeypatch.setattr(release, "package", capture)
    with pytest.raises(SystemExit, match="3way"):
        release.build(sizes, recipe)
    assert seen == ["r", "s"]


@pytest.mark.parametrize("key", ["r", "s"])
def test_synthetic_zip_round_trip(tmp_path, monkeypatch, key):
    from pathlib import Path
    from zipfile import ZipFile
    from archive_checkpoint import verify_test_zip
    import cp20_cp21a_package as pkg

    sizes = {f"synthetic{i:04}": (640, 360) for i in range(1000)}
    raw = {n: [[i % 12, .5, .5, .25, .25, .8]] for i, n in enumerate(sizes)}
    atoms = {n: [["b_reverse"]] for n in sizes}

    class Manifest:
        def iterdir(self):
            return (Path(n+".jpg") for n in sizes)

    monkeypatch.setattr(pkg, "verify_test_zip", lambda path, _: verify_test_zip(path, Manifest()))
    anchor = tmp_path/"control.zip"
    with ZipFile(anchor, "w") as archive:
        for n in sizes:
            archive.writestr(n+".txt", pkg.payload(raw[n]))
    folder = tmp_path/"candidate"
    result = pkg.package(key, sizes, raw, atoms, raw, raw, raw,
                         folder=folder, anchor=anchor, recipe={"synthetic": True})
    with ZipFile(folder/"results.zip") as archive:
        rows = pkg.parse(archive)
    assert rows.keys() == sizes.keys()
    assert result["gates"]["format_crc"]
    assert result["rare"]["boat"][0]["source"] == (
        ["b_reverse"] if key == "r" else ["vlm", "tm", "cp18a"])
    assert rows["synthetic0000"][0][5] < .8


def test_release_rejects_recipe_drift():
    with pytest.raises(ValueError, match="weights"):
        release.build({}, {"point": [1., 1.], "prune": False})


def test_real_test1000_release():
    from hashlib import sha256
    from zipfile import ZipFile
    from cp20_area_package import parse

    root = study.OUT / "packages"
    if not root.exists():
        pytest.skip("Run cp20_cp21b_package.py with local predictions first")
    ids = {p.stem for p in (study.DATA / "Test1000/visible").iterdir() if p.is_file()}
    assert len(ids) == 1000
    inputs = study.inputs("test1000", sorted(ids))
    recipe = study.read_json(study.OUT / "report.json")["recipe"]
    assert recipe["calibration"] == study.read_json(release.OLD / "calibration.json")["knots"]["s"]

    def validate(rows):
        assert rows.keys() == ids
        a = np.array([r for group in rows.values() for r in group])
        assert np.isfinite(a).all()
        c, x, y, w, h, s = a.T
        assert np.isin(c, range(12)).all()
        assert ((s > 0) & (s <= 1)).all()
        for mid, extent in ((x, w), (y, h)):
            assert (extent > 0).all()
            assert (mid - extent / 2 >= -1e-12).all()
            assert (mid + extent / 2 <= 1 + 1e-12).all()

    for view in study.VIEWS:
        validate(inputs["b_" + view])
    for name in ("vlm", "3way"):
        folder = root / name
        audit = study.read_json(folder / "audit.json")
        assert audit["recipe"] == recipe
        path = folder / "results.zip"
        assert path.stat().st_size == audit["bytes"] < 838860
        assert sha256(path.read_bytes()).hexdigest() == audit["sha256"]
        with ZipFile(path) as z:
            assert z.testzip() is None and len(z.namelist()) == 1000
            assert set(z.namelist()) == {n + ".txt" for n in ids}
            rows = parse(z)
        validate(rows)
        assert max(map(len, rows.values())) <= 100
        assert sum(map(len, rows.values())) == audit["stats"]["boxes"]
        assert audit["gates"]["rare"]
        if name == "3way":
            assert all(len(t) == 15 for t in audit["rare"].values())
            assert not any(r["previous_rank"] is None and r["source"] in (["tm"], ["cp18a"])
                           for t in audit["rare"].values() for r in t)
