import math
import unittest

import numpy as np
from cp20_relstd import CP, factor
from cp20_relstd_cross import frozen, frozen_refine
from cp20_relstd_extract import relative_std
from run_cp20_cross import aligned


class RelStdTests(unittest.TestCase):
    def test_units_and_axis_order(self):
        self.assertAlmostEqual(relative_std([1, .5, .5, .2, .1, .8], [20, 15, 40, 5]), .25)
        self.assertEqual(relative_std([1, 0, 0, 0, 0, 1], [1, 0, 0, 0]), 5.)

    def test_nonfinite_uncertainty(self):
        for v in [math.nan, math.inf, -1]:
            with self.assertRaises(ValueError):
                relative_std([1,.5,.5,.2,.1,.8], [0,v,0,0])

    def test_identity(self):
        for fn in ["exp", "inv"]:
            for r in [0., .35, 10000.]:
                self.assertEqual(.731 * factor(r,fn,0), .731)
                self.assertTrue(math.isfinite(factor(r,fn,4)))

    def test_frozen_quantiles(self):
        row=lambda s:[0,.5,.5,.2,.2,s]
        raw={"train":[row(v) for v in np.linspace(.01,.3,50)], "test":[row(.99)]}
        anchor={"train":[row(v) for v in np.linspace(.02,.4,50)]}
        x,y=frozen(raw,anchor,["train"])
        raw["test"]=[row(v) for v in np.linspace(0,1,101)]
        np.testing.assert_array_equal(x,frozen(raw,anchor,["train"])[0])
        mapped=aligned(raw,["test"],x,y)["test"]
        self.assertTrue(np.all(np.diff([r[5] for r in mapped])>=0))

    def test_all_cached_atoms_identity(self):
        from pathlib import Path
        if not Path("runs/cp20-relstd/raw_atoms").exists():
            self.skipTest("Requires the historical experimental caches")
        from cp20_relstd import Replay
        for split in ("val","test"):
            view = Replay(split,{})
            self.assertEqual(view.audit,dict.fromkeys([*CP,"sft_gray","sft_pseudocolor","sft_wevis4"],0.))
            if split == "test":
                with self.assertRaises(ValueError):
                    view.training_divisor(("exp",4.,"cp16a_only","val_median_norm"),list(view.rows[CP[0]]))

    def test_frozen_coordinates(self):
        a=[0,.5,.5,.3,.3,.5]
        b=[0,.52,.5,.3,.3,.5]
        reference=[[0,.51,.5,.3,.3,.5]]
        out=frozen_refine([[a],[b]],[1.,1.],reference)
        self.assertEqual(out[0][5],reference[0][5])
        self.assertAlmostEqual(out[0][1],.512)


if __name__=="__main__":
    unittest.main()
