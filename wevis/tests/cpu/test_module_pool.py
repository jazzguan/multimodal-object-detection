import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np

from eval_module_pool import Evaluation, audit, contribution, gate, greedy, grouped_folds
from import_module import check_rows, predictions, stats
from pool_fusion import Fusion, quantile_map
from pool_metrics import bootstrap, map_on, small_ap75


def options(**changes):
    return SimpleNamespace(**(dict(align=False, w_vlm=1., w_det=1., box_det_mult=1., iou_thr=.65) | changes))


def metadata(paradigm="vlm_whole", **changes):
    return dict(paradigm=paradigm, backbone_family="f", area_gate_norm=None,
                split_alignment="cp6_fold0", skip_lowres=False) | changes


class EngineTests(unittest.TestCase):
    def test_no_cliff_and_missing_eligible_source(self):
        large = [0,.5,.5,.4,.4,.8]
        small = [1,.1,.1,.1,.1,.8]
        meta = {"whole": metadata(), "tile": metadata("vlm_tile",area_gate_norm=[0,.02],skip_lowres=True)}
        boxes = {"whole": {n:[large,small] for n in ("hi","lo")}, "tile":{"hi":[],"lo":[small]}}
        engine = Fusion(meta,boxes,{"hi":(1920,1080),"lo":(640,360)},options(),{},[],"whole")
        cfg = {"whole":1.5,"tile":.5}
        np.testing.assert_allclose([r[5] for r in engine.image("hi",cfg)], [.8,.6])
        np.testing.assert_allclose([r[5] for r in engine.image("lo",cfg)], [.8,.8])

    def test_monotone_quantiles_and_no_test_fit(self):
        x,y = quantile_map([.1,.1,.4,.6], [.2,.4,.6,.8])
        np.testing.assert_allclose(y, [.3,.6,.8])
        np.testing.assert_allclose(np.interp([0,.1,.5,1],x,y), [.3,.3,.7,.8])
        meta = {"v":metadata(),"d":metadata("det_trimodal")}
        def row(s):
            return [0,.5,.5,.1,.1,s]
        train = {"v":{"val":[row(.2),row(.8)]},"d":{"val":[row(.1),row(.9)]}}
        test = {"v":{"test":[]},"d":{"test":[row(.1)]}}
        fusion = Fusion(meta,test,{"test":(640,360)},options(align=True),train,["val"],"v")
        self.assertAlmostEqual(fusion.image("test",{"v":1,"d":1})[0][5], .1)

    def test_nested_folds_and_fit_boundaries(self):
        scenes = {str(i):str(i//2) for i in range(20)}
        truth = {n:[[0,.5,.5,.1,.1]] for n in scenes}
        boxes = {"a":{n:[truth[n][0]+[.8]] for n in scenes}}
        engine = Evaluation({"a":metadata()},boxes,{n:(640,360) for n in scenes},
                            truth,scenes,options(align=True))
        original = engine.predict
        def checked(config, train, hold):
            self.assertTrue({scenes[n] for n in train}.isdisjoint(scenes[n] for n in hold))
            return original(config,train,hold)
        engine.predict = checked
        result, choices = engine.nested(("a",))
        self.assertEqual(set(result),set(scenes))
        self.assertEqual(len(choices),5)
        self.assertEqual(len(set(sum(grouped_folds(scenes,scenes),()))),20)

    def test_loo_reselection_prunes_duplicate(self):
        names = list("abcde")
        truth = {n:[[0,.5,.5,.1,.1]] for n in names}
        boxes = {m:{n:[truth[n][0]+[.8]] for n in names} for m in ("a","b")}
        engine = Evaluation({m:metadata() for m in boxes},boxes,{n:(640,360) for n in names},
                            truth,dict(zip(names,names)),options())
        both, _ = engine.nested(("a","b"))
        one, _ = engine.nested(("b",))
        full = map_on(both,truth,names)["map50_95"]
        self.assertEqual(contribution(full,map_on(one,truth,names)["map50_95"])["status"],"PRUNE_CANDIDATE")

    def test_family_replacement(self):
        meta = {m:metadata(backbone_family=f) for m,f in zip("abc","xyx")}
        values = {"a":.5,"b":.4,"c":.4,"ab":.6,"bc":.9}
        result = greedy(meta,meta,lambda cfg:values.get("".join(sorted(cfg)),0))
        self.assertEqual(set(result),{"b","c"})

    def test_cross_pool_geometry_weight_is_decoupled(self):
        meta = {"v":metadata(), "d":metadata("det_trimodal"), "e":metadata("det_rgb_ext")}
        boxes = {m:{"img":[[0,x,.5,.4,.4,.8]]} for m,x in zip("vde",[.48,.50,.52])}
        cfg = dict.fromkeys(meta,1.)
        fusion = Fusion(meta,boxes,{"img":(1920,1080)},options(box_det_mult=2.),{},[],"v")
        row, = fusion.image("img",cfg)
        self.assertAlmostEqual(row[1], (.48+2*.50+2*.52)/5)
        self.assertAlmostEqual(row[5], .8)

    def test_small_inclusive_and_bootstrap(self):
        pred = {"a":[[0,.5,.5,.5,.5,.8]]}
        gt = {"a":[pred["a"][0][:5]]}
        self.assertEqual(small_ap75(pred,gt,{"a":(64,64)}),1.)
        self.assertEqual(bootstrap(pred,gt,{"a":"scene"},10),[1.,1.])

    def test_audit_veto(self):
        def dist(scores):
            return stats({"img":[[0,.5,.5,.2,.2,s] for s in scores]}, {"img":(640,360)})
        drift = audit(dist([.1]*11),dist([.2]*10))
        self.assertEqual(drift["alerts"],["q50_collapse"])
        values = dict.fromkeys(("map50_95","common9","gt_weighted","map75","small_ap75","360p","light_ap"),.6)
        baseline = dict.fromkeys(values,.5)
        self.assertFalse(gate(values,baseline,{"a":contribution(.6,.5)},drift)["submit"])

    def test_invalid_inputs(self):
        for row in ([0,.5,.5,.1,.1,float("nan")],[0,.99,.5,.1,.1,.5],[1.1,.5,.5,.1,.1,.5]):
            with self.assertRaises(ValueError):
                check_rows([row],"invalid")
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"results.zip"
            with ZipFile(p,"w") as z:
                z.writestr("a/x.txt","")
                z.writestr("b/x.txt","")
            with self.assertRaisesRegex(ValueError,"duplicate"):
                predictions(p)


if __name__ == "__main__":
    unittest.main()
