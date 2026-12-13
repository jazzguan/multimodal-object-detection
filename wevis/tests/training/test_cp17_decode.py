import unittest

import torch

from cp17_detector import decode, fuse


def view(boxes, scores, labels=None):
    return (torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            torch.tensor(scores), torch.tensor(labels or [0] * len(scores), dtype=torch.long))


class DecodeTest(unittest.TestCase):
    def test_raw_top100(self):
        logits = torch.arange(360).float().reshape(1, 120, 3) / 100
        centers = torch.arange(120).float().remainder(8) / 16 + .25
        boxes = torch.stack((centers, centers.flip(0), centers/2, centers/4), dim=1)
        output = dict(pred_logits=logits, pred_boxes=boxes.unsqueeze(0))
        rows = fuse([decode(output, False)])
        scores, ids = logits.sigmoid().flatten().topk(100)
        self.assertEqual(rows, [[int(i % 3), *boxes[i // 3].tolist(), float(s)]
                                for i, s in zip(ids, scores)])

    def test_one_vote_per_view(self):
        box = [0, 0, .5, .5]
        a = view([box, box], [.90, .02])
        b = view([box], [.80])
        rows = fuse([a, b])
        self.assertEqual(len(rows), 2)
        self.assertAlmostEqual(rows[0][-1], .85)
        self.assertAlmostEqual(rows[1][-1], .01)

    def test_yolo_class_nms(self):
        box = [0, 0, .5, .5]
        rows = fuse([view([box] * 3, [.9, .8, .7], [0, 0, 1])], yolo=True)
        self.assertEqual([r[0] for r in rows], [0, 1])

    def test_tile_coverage(self):
        big, small = [0, 0, .11, .08], [0, 0, .09, .08]
        whole = view([big, small], [.9, .8], [0, 1])
        tile = view([small, small], [.7, .6], [0, 1])
        rows = fuse([whole, whole] + [tile] * 4, tile_count=4)
        self.assertAlmostEqual(rows[0][-1], .9)
        self.assertAlmostEqual(rows[1][-1], (2*.8 + .5*.6) / 2.5)
        self.assertAlmostEqual(rows[2][-1], .5*.7 / 2.5)


if __name__ == "__main__":
    unittest.main()
