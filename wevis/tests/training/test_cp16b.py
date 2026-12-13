import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
from packed_cp16b import depth_channels, flip_pair, packed_prompt, packed_views, promote


class PackedTest(unittest.TestCase):
    def test_depth(self):
        raw = np.array([[0, 1, 2, 65535], [0, 1, 2, 65535]], dtype=np.uint16)
        for a in [raw, raw * 0, np.full_like(raw, 123)]:
            for size in [(4, 2), (2, 1)]:
                g, b = map(np.asarray, depth_channels(a, size))
                valid = a > 0 if size == (4, 2) else a[1::2, 1::2] > 0
                np.testing.assert_array_equal(b, valid * 255)
                np.testing.assert_array_equal(g > 0, valid)
        self.assertEqual(list(np.asarray(depth_channels(raw, (4, 2))[0])[0]), [0, 1, 1, 255])

    def test_views(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp, f"{i}.png") for i in range(3)]
            for w, h in [(640, 360), (1920, 1080)]:
                a = np.broadcast_to(np.arange(w, dtype=np.uint16), (h, w))
                for p in paths[:2]:
                    Image.fromarray(a.astype(np.uint8)).save(p)
                Image.fromarray(a).save(paths[2])
                views = packed_views(paths, 1920, 960)
                self.assertEqual([im.size for im in views], [(w, h), (min(w, 960), min(h, 540))])
                flipped, boxes = flip_pair(views, [[2, .125, .5, .1, .1]])
                self.assertEqual(boxes, [[2, .875, .5, .1, .1]])
                for before, after in zip(views, flipped):
                    np.testing.assert_array_equal(np.asarray(before)[:, ::-1], np.asarray(after))
                if w == 640:
                    np.testing.assert_array_equal(np.asarray(views[0])[:, :, 0], np.asarray(views[1])[:, :, 0])

    @unittest.skipUnless(os.getenv("CP16B_REAL_TEST"), "requires offline DGX weights and Train2000")
    def test_native_grounding(self):
        import random
        from transformers import AutoProcessor
        from compare_vlm import PROMPT
        from data import _read_labels
        from packed_cp16b import packed_sample
        from run_cp16a import FOLD, MODEL, read
        from sft_data import format_boxes

        processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
        for i in range(1001):
            ids = processor.tokenizer.encode(f"<{i}>", add_special_tokens=False)
            self.assertEqual(len(ids), 1)
            self.assertEqual(processor.tokenizer.decode(ids), f"<{i}>")
        self.assertTrue(format_boxes([[0, .5, .5, 1, 1]]).startswith(
            "<ref>person</ref><box><0><0><1000><1000></box>"))
        rows = read(FOLD / "val.json")
        for suffix in (".jpg", ".png"):
            row = next(r for r in rows if r["name"].endswith(suffix))
            views = packed_views(row["images"], 1920, 960)
            flipped, answer = packed_sample(row, 1920, 960, random.Random(1))
            for before, after in zip(views, flipped, strict=True):
                np.testing.assert_array_equal(np.asarray(before)[:, ::-1], np.asarray(after))
            rgb = Path(row["images"][0])
            labels = _read_labels(rgb.parent.parent / "labels" / (rgb.stem + ".txt")).tolist()
            self.assertEqual(answer, format_boxes([[c, 1-x, y, w, h] for c, x, y, w, h in labels]))
            content = [{"type": "image"}] * 2 + [{"type": "text", "text": packed_prompt(PROMPT)}]
            prefix = processor.apply_chat_template([{"role": "user", "content": content}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False)
            batch = processor(text=[prefix], images=views, return_tensors="pt")
            print(rgb.name, batch.image_grid_thw.tolist(), batch.input_ids.shape[1])
            self.assertEqual(len(batch.image_grid_thw), 2)
            self.assertLessEqual(batch.input_ids.shape[1] + 2048, 8192)

    def test_prompt_gate(self):
        query = "Locate all the instances that match the following description: person."
        self.assertEqual(packed_prompt(query), "Image 1 is RGB. Image 2 is a pixel-aligned sensor image "
                         "with R = infrared, G = normalized depth, B = depth-valid mask. " + query)
        self.assertTrue(promote(.45, 0, 0))
        for args in [(.449999, 0, 0), (.5, 1, 0), (.5, 0, 1), (float("nan"), 0, 0)]:
            self.assertFalse(promote(*args))


if __name__ == "__main__":
    unittest.main()
