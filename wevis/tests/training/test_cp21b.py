import os
import re
import unittest
from collections import Counter
from unittest.mock import Mock, patch
import torch
from compare_vlm import parse_wevis, PROMPT
from cp21b import REVERSE, bidirectional_query, promote, token_weights
from data import CLASS_NAMES
from sft_data import format_boxes, prompt_for


class GroundingTest(unittest.TestCase):
    def test_reverse(self):
        answer = format_boxes([[i, .1+i*.05, .5, .04, .05] for i in range(12)])
        forward = bidirectional_query(answer, Mock(random=lambda: .5))
        prompt, reverse = bidirectional_query(answer, Mock(random=lambda: .499))
        self.assertEqual(forward, (PROMPT, answer))
        self.assertEqual(prompt, prompt_for(CLASS_NAMES[::-1]))
        self.assertEqual(reverse.split(", "), answer.split(", ")[::-1])
        boxes = parse_wevis(answer, [])[0]
        self.assertEqual([b[0] for b in boxes], list(range(12)))
        self.assertEqual(parse_wevis(reverse, [])[0][::-1], boxes)

    def check_weights(self, tokenizer=None):
        answer = format_boxes([[0, .02, .05, .04, .1], [0, .9, .9, .2, .2]])
        for raw in (answer, ", ".join(answer.split(", ")[::-1])):
            text = raw + "<|im_end|>"
            if tokenizer:
                enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
                offsets = enc.offset_mapping
                self.assertEqual(tokenizer.decode(enc.input_ids), text)
            else:
                offsets = [m.span() for m in re.finditer(r"<[^>]+>|none|.", text)]
            weights = token_weights(text, offsets)
            expected = []
            for a, b in offsets:
                piece = text[a:b]
                if piece == "none":
                    expected.append(1.)
                elif piece in {"<0>", "<40>", "<100>"}:
                    expected.append(2.)
                elif piece in {"<800>", "<1000>"}:
                    expected.append(1.5)
                else:
                    expected.append(.5)
            self.assertEqual(weights, expected)
            self.assertEqual(Counter(weights), {2.:4, 1.5:4, 1.:11, .5:len(weights)-19})
            w = torch.tensor(weights)
            self.assertTrue(torch.isfinite((torch.ones_like(w)*w).sum()/w.sum()))
            print(raw[:20], Counter(weights))

    def test_weights(self):
        self.check_weights()
        with self.assertRaises(ValueError):
            token_weights("none", [(0, 2), (2, 4)])

    @unittest.skipUnless(os.getenv("CP21B_REAL"), "offline DGX tokenizer")
    def test_real(self):
        from transformers import AutoProcessor
        from run_cp16a import MODEL
        self.check_weights(AutoProcessor.from_pretrained(MODEL, local_files_only=True).tokenizer)

    @unittest.skipUnless(os.getenv("CP21B_REAL"), "offline DGX training dependencies")
    def test_loss(self):
        from train_wevis import loss_on
        from transformers import AutoProcessor
        from run_cp16a import MODEL
        processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
        answer = format_boxes([[0, .02, .05, .04, .1], [0, .9, .9, .2, .2]])
        text = answer + "<|im_end|>"
        enc = processor.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        ids = torch.tensor([enc.input_ids])
        logits = torch.randn(1, ids.numel()+1, int(ids.max())+1, requires_grad=True)
        model = Mock(return_value=Mock(logits=logits))
        args = model, processor, {"answer":answer}, 1920
        with patch("train_wevis.prepare", return_value=({}, ids)):
            default = loss_on(*args)
            actual = loss_on(*args, coord_loss_weight=True)
        ce = torch.nn.functional.cross_entropy
        self.assertTrue(torch.equal(default, ce(logits[0,:-1], ids.flatten())))
        w = torch.tensor(token_weights(text, enc.offset_mapping))
        expected = (ce(logits[0,:-1], ids.flatten(), reduction="none")*w).sum()/w.sum()
        self.assertTrue(torch.equal(actual, expected))
        actual.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_gate(self):
        m = dict(map50_95=.455, light=.43)
        audit = dict(records=1200, retries=0, parse_errors=0, truncations=0)
        self.assertTrue(promote(m, audit))
        for k in m:
            self.assertFalse(promote({**m, k:m[k]-1e-8}, audit))
        for k in audit:
            self.assertFalse(promote(m, {**audit, k:1}))


if __name__ == "__main__":
    unittest.main()
