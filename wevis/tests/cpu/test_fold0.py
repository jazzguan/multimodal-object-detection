import json

import pytest

from eval_fold0 import check_training, load_rows, verify


def test_fold0_release():
    info, scenes, runs, leg, cp = verify()
    assert len(scenes) == 400 and len(set(scenes.values())) == 310
    assert sum(map(len, leg.values())) == 8105
    assert all(len(rows) == 150 for rows in cp.values())
    assert sum(map(len, runs["two_way"].values())) == 13690
    assert len(runs["historical_29"]) == 29
    assert info["metrics"]["two_way"]["map50_95"] == pytest.approx(.5642211279512703)
    assert info["metrics"]["historical_29"]["map50_95"] == pytest.approx(.63284503461114)


def test_training_overlap_checks_scenes_and_unknown_ids(tmp_path):
    groups = {"a": "road", "b": "road", "c": "yard"}
    path = tmp_path / "images.txt"
    path.write_text("D:\\NN\\visible\\c.png\n", encoding="utf8")
    check_training(path, groups, {"a"})
    path.write_text("D:/NN/visible/b.jpg\n", encoding="utf8")
    with pytest.raises(ValueError, match="0 images, 1 shared scene"):
        check_training(path, groups, {"a"})
    path.write_text("missing.jpg\n", encoding="utf8")
    with pytest.raises(ValueError, match="unknown training"):
        check_training(path, groups, {"a"})


def test_candidate_box_formats_and_stems(tmp_path):
    path = tmp_path / "new.json"
    path.write_text(json.dumps({"0001.png": [[2, .25, .125, .75, .875, .8]], "0002": []}))
    boxes = load_rows(path, ["0001", "0002"], "xyxy")
    assert boxes == {"0001": [[2, .5, .5, .5, .75, .8]], "0002": []}
    with pytest.raises(ValueError, match="missing"):
        load_rows(path, ["0001", "0002", "0003"])
    path.write_text('{"0001":[],"0001.jpg":[]}')
    with pytest.raises(ValueError, match="duplicate"):
        load_rows(path, ["0001"])
    path.write_text('{"0001":[[0,200,300,80,40,1]]}')
    with pytest.raises(ValueError, match="invalid box"):
        load_rows(path, ["0001"])
