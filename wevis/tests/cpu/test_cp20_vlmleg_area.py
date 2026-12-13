import copy
import math
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from archive_checkpoint import verify_test_zip
from cp20_cp18a_3fold import quantize_and_package
from cp20_vlmleg_area import BASE, OUT, REG, calibrated, context, cp_input, merge, read_json, scale_vlm_leg
from cp20_vlmleg_audit import CONTROL
from run_cp20_cross import DATA


class LegTests(unittest.TestCase):
    def test_bounds_copy_and_order(self):
        p={"frame":[[1,.5,.5,1.,1.,.9],[0,.5,.5,.001,.001,.2]],"empty":[]}
        orig=copy.deepcopy(p)
        s=scale_vlm_leg(p,1.,.01)
        self.assertEqual(s["empty"],[])
        self.assertEqual([r[:5] for r in s["frame"]],[r[:5] for r in p["frame"]])
        self.assertEqual(s["frame"][0][-1],.999999)
        self.assertAlmostEqual(s["frame"][1][-1],.002)
        self.assertEqual(p,orig)
        self.assertTrue(np.isfinite(s["frame"]).all())
        s=scale_vlm_leg(p,0.,.01)
        self.assertEqual(s,p)
        s["frame"][0][5]=0.
        self.assertEqual(p,orig)

    def test_invalid_values(self):
        for args in [(math.nan,.01),(.2,0.),(.2,math.inf),(.2,.01,.5,.2),(.2,.01,.01,.25,0)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                scale_vlm_leg({},*args)
        for i in range(6):
            for v in (math.nan,math.inf):
                r=[0,.5,.5,.2,.2,.1]
                r[i]=v
                with self.assertRaises(ValueError):
                    scale_vlm_leg({"n":[r]},.12,.02)

    def test_test1000_identity_and_inputs(self):
        from pathlib import Path
        if not Path("runs/cp20-stage0/vlm_v2a_split_cp9/test1000.json").exists():
            self.skipTest("Requires the historical experimental caches")
        sizes=context()[2]["Test1000"]
        ids=sorted(sizes)
        v=calibrated("39",ids,True)
        cp=cp_input(ids,True)
        tm=read_json(REG/"teammate/test1000.json")
        originals=copy.deepcopy((cp,tm))
        identity=scale_vlm_leg(v,0.,.02)
        for t in (None,tm):
            ref=merge(v,t,cp,ids)
            actual=merge(identity,t,cp,ids)
            self.assertEqual(actual,ref)
            merge(scale_vlm_leg(v,.12,.02),t,cp,ids)
        self.assertEqual((cp,tm),originals)
        OUT.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=OUT) as d:
            folder=Path(d).resolve()
            quantize_and_package(folder,actual[0],sizes,
                                 read_json(BASE/"results-summary.json")["audit_vs_cp14b"]["candidate"])
            path=folder/"results.zip"
            verify_test_zip(path,DATA/"Test1000/visible")
            with ZipFile(path) as after, ZipFile(CONTROL) as before:
                self.assertEqual(len(after.namelist()),1000)
                self.assertEqual(set(after.namelist()),set(before.namelist()))
                for n in before.namelist():
                    self.assertEqual(after.read(n),before.read(n),n)
                    for line in after.read(n).splitlines():
                        c,x,y,w,h,s=map(float,line.split())
                        self.assertTrue(0<=c<12 and 0<s<=1)
                        self.assertTrue(0<w<=2*min(x,1-x)+1e-12)
                        self.assertTrue(0<h<=2*min(y,1-y)+1e-12)


if __name__=="__main__":
    unittest.main()
