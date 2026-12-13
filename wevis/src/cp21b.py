"""Full-class ordering and exact answer-token supervision."""
import re
from compare_vlm import PROMPT
from data import CLASS_NAMES
from sft_data import prompt_for

REVERSE = prompt_for(list(reversed(CLASS_NAMES)))


def bidirectional_query(answer, rng):
    groups = answer.split(", ")
    if len(groups) != len(CLASS_NAMES):
        raise ValueError("Expected every class")
    if rng.random() < .5:
        return REVERSE, ", ".join(reversed(groups))
    return PROMPT, answer


def token_weights(text, offsets):
    # Dedicated coordinate and none tokens must each occupy one exact span.
    spans = {m.span(): 1. for m in re.finditer(r"\bnone\b", text)}
    for box in re.finditer(r"(?:<\d+>){4}", text):
        coords = list(re.finditer(r"<(\d+)>", box[0]))
        x1, y1, x2, y2 = (int(c[1]) for c in coords)
        weight = 2. if (x2-x1)*(y2-y1) <= 4000 else 1.5
        for c in coords:
            spans[box.start()+c.start(), box.start()+c.end()] = weight
    weights = [spans.pop(tuple(span), .5) for span in offsets]
    if spans or not weights or sum(w > 1 for w in weights) != len(re.findall(r"<\d+>", text)):
        raise ValueError("Misaligned grounding tokens")
    return weights


def promote(merged, audit):
    return (merged["map50_95"] >= .455 and merged["light"] >= .43
            and audit["records"] == 1200
            and audit["truncations"] == audit["parse_errors"] == audit["retries"] == 0)
