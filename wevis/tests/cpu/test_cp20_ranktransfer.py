import numpy as np
import pytest

from cp20_ranktransfer import area, fit_cdf, project, transfer
from cp20_rankcoord import consensus, mutual, refine


def row(x=0.5, s=0.4):
    return [4, x, 0.5, 0.2, 0.2, s]


def group(**sources):
    return dict(fused=row(), vlm_row_id=0 if "vlm" in sources else None, sources=sources)


@pytest.mark.parametrize("k", [32, 128])
def test_fit_only_and_monotonic(k):
    u = {"fit": [row(s=s) for s in np.linspace(0.01, 0.8, 500)], "hold": [row(s=0.99)]}
    y = {"fit": [row(s=r[5] ** 0.5) for r in u["fit"]]}
    nodes = fit_cdf(u, y, ["fit"], k)
    assert np.all(np.diff(nodes) > 0)
    assert all(len(a) == k + 2 and a[0] == 0 and a[-1] == 1 for a in nodes)
    assert nodes[1][-2] < project(u, ["hold"], nodes)["hold"][0] < 1
    with pytest.raises(ValueError):
        fit_cdf(u, {"fit": [row()] * 500}, ["fit"], k)


@pytest.mark.parametrize("three,weight", [(True, 0.5), (False, 0.75)])
def test_transfer_keeps_tied_clusters(three, weight):
    groups = [group(cp18=row()), group(vlm=row(), cp18=row())]
    index = {}

    def apply(mode, lam):
        return transfer({"a": groups}, {"a": [0.6]}, mode, lam, three, order=index)["a"]

    assert apply("A1", 0) == [row(), row()]
    assert index["a"] == [0, 1]
    assert apply("A1", 1)[0][5] == pytest.approx(0.4 + weight * 0.2)
    assert index["a"] == [1, 0]
    assert apply("A1", 1)[1] == row()
    assert apply("A2", 1)[1][5] == 0.4 * area(row(), 0.05)
    assert apply("A1post", 1)[0][5] == pytest.approx((0.4 + weight * 0.2) * area(row(), 0.05))


def test_mutual_ties_class_and_occupied_votes():
    v = group(vlm=row())
    d = group(tm=row(0.54))
    assert mutual([v, d]) == {0: d["sources"]["tm"][1:5]}
    assert not mutual([v, d, d])
    assert not mutual([v, v, d])
    assert not mutual([v, group(tm=row(0.54), vlm=row(0.54))])
    assert not mutual([v, group(tm=row(0.51))])
    assert not mutual([v, group(tm=row(0.58))])
    d["sources"]["tm"][0] = 6
    assert not mutual([v, d])


def test_coordinate_rank_invariance():
    groups = [group(vlm=row(), tm=row(0.515), cp18=row(0.485)), group(cp18=row())]
    target = consensus(groups)
    assert target[0][0] == pytest.approx(0.505)
    updated = refine(groups, target, 0.5)
    assert updated[0][1] == pytest.approx(0.5025)
    assert updated[1][1] == 0.5
    assert [r[5] for r in updated] == [0.4 * area(row(), 0.05)] * 2
