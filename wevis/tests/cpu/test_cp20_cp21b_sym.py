from cp20_cp21b_sym import scale, rescale, VIEWS
from cp20_cp21b_sym_audit import eligible


def test_holdout_excluded_and_coordinates_unchanged():
    data = {k: {"fit": [[4, .5, .5, .1, .1, .4 if k.startswith("b_") else .2]],
                "hold": [[4, .5, .5, .1, .1, .8]]}
            for k in ["highres", "mirror", *("b_"+v for v in VIEWS)]}
    factor = scale(data, ["fit"])
    assert factor == .5
    adjusted = rescale(data, factor)
    for k in adjusted:
        assert adjusted[k]["hold"][0] == [4, .5, .5, .1, .1, .4]
        assert data[k]["hold"][0][-1] == .8


def test_gate_boundaries():
    row = dict(metrics={"pure": dict(map50_95=.544, sign_ap75=.35, small_ap75=.22),
                        "clean": dict(map50_95=.54), "400": dict(map50_95=.5625),
                        "29": dict(map50_95=.632)}, paired={"44": [.001, .01]})
    assert eligible(row, row)
    row["paired"]["44"][0] = 0
    assert not eligible(row, row)
