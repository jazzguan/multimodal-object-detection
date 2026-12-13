"""Synthetic tests require no prediction assets."""
import pytest
import numpy as np
import cp20_cp21a as study
from cp20_cp21a import Pool, CP, choose, checked, frozen, aligned
from cp20_cp21a_package import qualifies
from cp20_cp21a_validate import DET, cross, paired
from cp20_relstd_cross import merge

ROW = [4,.5,.5,.2,.2,.5]


@pytest.mark.parametrize("bad",[[12,*ROW[1:]],ROW[:-1],ROW[:-1]+[float("nan")],
                                ROW[:3]+[0,.1,.5],ROW[:-1]+[1.1]])
def test_invalid(monkeypatch,bad):
    monkeypatch.setattr(study,"read_json",lambda _:{"n":[bad]})
    with pytest.raises(ValueError):
        checked("val400",["n"])


def test_wrong_stems(monkeypatch):
    monkeypatch.setattr(study,"read_json",lambda _:{"other":[ROW]})
    with pytest.raises(ValueError):
        checked("test1000",["n"])


def test_protection():
    ok = dict(map50_95=.51,small_ap75=.21,light_ap=.523)
    ok["360p"] = .538
    assert choose([dict(ok,map50_95=.7,light_ap=.522),ok])==1
    assert choose([dict(ok,small_ap75=.18),dict(ok,light_ap=.51)])==1


def test_pool():
    p = Pool.__new__(Pool)
    p.sizes = {"n":(640,360)}
    p.recipes = [({"gray_cp11_tiles":1,"wevis4_tiles":2},.005,False)]
    tiny = [8,.5,.5,.02,.02,.4]
    p.rows = {k:{"n":[ROW,tiny]} for k in (*CP,"highres","mirror","gray_cp11_tiles","wevis4_tiles")}
    p.rows["mirror"]["n"] = []
    pred,src = p.predict(["n"],0,(1.5,.5))
    assert src["n"]==[[*CP,"highres"],[*CP,"highres","gray_cp11_tiles"]]
    assert pred["n"][0][5]==pytest.approx(5.5*.5/7)
    assert pred["n"][1][5]==pytest.approx(3.5*.4/4)


@pytest.mark.parametrize("with_tm",[False,True])
def test_exact_cross(with_tm):
    p = {"a":[ROW],"b":[]}
    cp = {"a":[ROW],"b":[ROW[:-1]+[.049]]}
    t = p if with_tm else None
    assert cross(p,t,cp,list(p),DET["s"])==merge(p,t,cp,list(p))


def test_frozen():
    fit = {"a":[ROW[:-1]+[s] for s in np.linspace(.01,.4,20)]}
    p = dict(fit,test=[ROW])
    x,y = frozen(p,p,["a"])
    np.testing.assert_allclose(y,2.2*x)
    p["test"] = []
    np.testing.assert_equal(frozen(p,p,["a"]),(x,y))
    assert aligned(p,["test"],x,y)=={"test":[]}


def test_strict_dominance():
    m = lambda v:dict(metrics=dict(map50_95=v))
    r = {n:dict(s=m(.5),t=m(.51)) for n in ("400","77","29")}
    assert qualifies(r,"t")
    r["77"]["t"] = m(.5)
    assert not qualifies(r,"t")
    np.testing.assert_allclose(paired(np.array([.4,.7]),np.array([.3,.6])),[.1,.1])
