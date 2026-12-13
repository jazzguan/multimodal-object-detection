import unittest
from pathlib import Path
import torch
import numpy as np
from cp17_detector import COCO, ROOT, Samples, read, covered_tiles, fuse, seam_keep, tile_crops
from eval_cp18a import metrics, xclass
from merge_cp18a_folds import flat_vote
from test_cp17_decode import view


class CP18Test(unittest.TestCase):
    def test_seams(self):
        boxes = torch.tensor([[0., 0., .2, .2], [.8, .8, 1., 1.], [.1, .1, .997, .8]])
        self.assertEqual(seam_keep(boxes, (0, 0, 60, 60), 100, 100).tolist(), [True, False, False])
        self.assertEqual(seam_keep(boxes, (40, 40, 100, 100), 100, 100).tolist(), [False, True, True])

    def test_coverage(self):
        regions = np.array(tile_crops(100, 100)) / 100
        for center, count in (([.15, .15], 1), ([.5, .15], 2), ([.5, .5], 4)):
            box = np.r_[np.array(center)-.02, np.array(center)+.02]
            self.assertEqual(covered_tiles(box, regions), count)
            empty = view([], [])
            rows = fuse([empty, view([box.tolist()], [.8]), empty, empty, empty],
                        tile_count=4, tile_regions=regions)
            self.assertAlmostEqual(rows[0][-1], .8/count*.5/1.5)

    def test_xclass(self):
        box = [.5, .5, .2, .2]
        rows = [[6, *box, .8], [5, *box, .65], [11, *box, .2], [6, .1, .1, .1, .1, .14]]
        self.assertEqual([r[-1] for r in xclass(rows)], [.8, .65, .14, .06])
        self.assertEqual(rows[2][-1], .2)

    def test_five_fold_vote(self):
        box = [6, .5, .5, .2, .2]
        rows = flat_vote([[box+[.8], box+[.2]], [box+[.7]], [], [], []])
        np.testing.assert_allclose([r[-1] for r in rows], [.3, .04])

    @unittest.skipUnless((COCO / "fold0/val_coco.json").exists() and
                         (ROOT / "runs/cp17a/module_export/fold0_val.json").exists(), "Fold 0 assets required")
    def test_historical_fold0(self):
        samples = Samples("val", 0)
        pred = read(ROOT / "runs/cp17a/module_export/fold0_val.json")
        after = {n: xclass(rows) for n, rows in pred.items()}
        before_map = metrics(pred, samples)["map50_95"]
        after_map = metrics(after, samples)["map50_95"]
        self.assertGreater(after_map, before_map)

        def ghosts(cache):
            count = 0
            for rows in cache.values():
                arr = np.asarray(rows).reshape(-1, 6)
                cars = arr[(arr[:, 0] == 6) & (arr[:, 5] >= .15)]
                for tri in arr[(arr[:, 0] == 11) & (arr[:, 5] >= .15)]:
                    hi = cars[tri[5] < .75 * cars[:, 5]]
                    left = np.maximum(tri[1:3] - tri[3:5]/2, hi[:, 1:3] - hi[:, 3:5]/2)
                    right = np.minimum(tri[1:3] + tri[3:5]/2, hi[:, 1:3] + hi[:, 3:5]/2)
                    overlap = np.maximum(right-left, 0).prod(1)
                    count += int(np.any(overlap >= .95*(tri[3:5].prod()+hi[:, 3:5].prod(1)-overlap)))
            return count

        before_count, after_count = ghosts(pred), ghosts(after)
        print(f"Historical mAP {before_map:.8f} -> {after_map:.8f}; car/tricycle >= .15: {before_count} -> {after_count}")
        self.assertGreater(before_count, 0)
        self.assertEqual(after_count, 0)
