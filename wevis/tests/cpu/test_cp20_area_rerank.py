import copy
import math
import unittest
from collections import Counter

from cp20_area_rerank import rerank_area


class AreaTests(unittest.TestCase):
    def setUp(self):
        self.pred = {"a": [[i, .5, .5, w, h, .8] for i, (w, h) in enumerate(
            [(0, 0), (.01, .01), (.2, .2), (.5, .5), (1, 1)])], "empty": []}

    def test_identity_boundary_and_stable_order(self):
        original = copy.deepcopy(self.pred)
        self.assertEqual(rerank_area(self.pred, 0), original)
        rows = rerank_area(self.pred, .2)["a"]
        self.assertEqual([r[0] for r in rows], [3, 4, 2, 0, 1])
        for row, expected in zip(rows, [1, 1, (.04/.25)**.2, (.0001/.25)**.2, (.0001/.25)**.2]):
            self.assertAlmostEqual(row[5], .8*expected)
            self.assertTrue(0 < row[5] <= .8)
        self.assertEqual(Counter(tuple(r[:5]) for r in rows), Counter(tuple(r[:5]) for r in original["a"]))
        self.assertEqual(self.pred, original)

    def test_reject_invalid(self):
        for args in [(-1,), (math.inf,), (math.nan,), (.1, 0), (.1, .3, .2), (1e10,)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                rerank_area(self.pred, *args)
        for row in [[0, .5, .5, math.nan, .2, .1], [0, .5, .5, .2, .2, math.inf],
                    [12, 0, 0, 0, 0, .1], [0, 0, 0, 0, 0, 0]]:
            with self.assertRaises(ValueError):
                rerank_area({"a": [row]}, .2)
        with self.assertRaises(ValueError):
            rerank_area({"a": self.pred["a"]*21}, .2)

    def test_duplicate_boxes_and_full_capacity(self):
        rows = [[3, .5, .5, .1, .1, (100-i)/100] for i in range(100)]
        out = rerank_area({"a": rows[::-1]}, .2)["a"]
        self.assertEqual(len(out), 100)
        self.assertEqual([r[5] for r in out], sorted((r[5] for r in out), reverse=True))
        self.assertEqual(rerank_area({"a": rows[::-1]}, 0)["a"], rows[::-1])

    def test_custom_area_bounds(self):
        out = rerank_area(self.pred, 1, .02, .04)["a"]
        self.assertEqual([r[0] for r in out], [2, 3, 4, 0, 1])
        self.assertEqual([r[5] for r in out], [.8, .8, .8, .4, .4])
