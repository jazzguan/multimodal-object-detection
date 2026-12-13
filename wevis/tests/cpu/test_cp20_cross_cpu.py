"""Exercise all seven source combinations through the compiled Windows extension."""
import unittest
import numpy as np
from run_cp20_cross import pack, fuse


class FusionTest(unittest.TestCase):
    def setUp(self):
        sources = []
        self.weights = (1.5, 1., .5)
        self.scores = (.8, .7, .6)
        for s in range(3):
            sources.append({"sample":[[mask,.5+.005*s,.5,.2,.2,self.scores[s]]
                                      for mask in range(1,8) if mask & (1<<s)]})
        self.inputs = pack(sources,["sample"])

    def call_fuse(self, coords=(1,1,1), mult=None, boost=1.):
        return fuse(self.inputs,["sample"],self.weights,coords,(0,0,0),.7,boost,mult)[0]

    def test_identity(self):
        for boost in (1.,1.12):
            old = self.call_fuse(boost=boost)
            identity = self.call_fuse(boost=boost,mult=np.ones(8))
            self.assertEqual(old.tobytes(),identity.tobytes())
            self.assertEqual(np.abs(old-identity).max(),0.)
            for c,*_,score in old:
                m=int(c)
                expected=sum(w*s for i,(w,s) in enumerate(zip(self.weights,self.scores)) if m & (1<<i))
                self.assertEqual(score,expected*(boost if m&3==3 else 1.)/sum(self.weights))

    def test_mask(self):
        factors=(1,1,.6,1,.5,1,1,1)
        orig={int(r[0]):r for r in self.call_fuse()}
        updated=self.call_fuse(mult=factors)
        self.assertEqual(set(orig),set(range(1,8)))
        for row in updated:
            m=int(row[0])
            np.testing.assert_array_equal(row[:5],orig[m][:5])
            self.assertAlmostEqual(row[5],orig[m][5]*factors[m],places=15)

    def test_coordinates(self):
        coords=(1.,1.5,2.5)
        orig=self.call_fuse()
        result=self.call_fuse(coords=coords)
        np.testing.assert_array_equal(orig[:,[0,5]],result[:,[0,5]])
        self.assertNotEqual(orig[0,1],result[0,1])
        for r in result:
            src=[i for i in range(3) if int(r[0]) & (1<<i)]
            mass=[self.weights[i]*self.scores[i]*coords[i] for i in src]
            self.assertAlmostEqual(r[1],np.average([.5+.005*i for i in src],weights=mass))
