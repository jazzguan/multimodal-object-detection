"""Compact local SFT targets and token-aligned scores for the two CP12 decoders."""
import json
import math
import re

from compare_vlm import COORDINATE, REFERENCE, box_row
from data import CLASS_NAMES


def prompt(family):
    axes = "ymin,xmin,ymax,xmax" if family == "gemma" else "xmin,ymin,xmax,ymax"
    key = "box_2d" if family == "gemma" else "bbox_2d"
    return ("Detect every instance in these aligned visible, infrared and depth images. "
            "Classes in output order: " + ", ".join(CLASS_NAMES) +
            '. Return only a JSON array of {"' + key + '":[' + axes +
            '],"label":"class name"} objects, using integer coordinates from 0 to 1000. '
            "Sort boxes within each class by left then top. Return [] for no detections.")


def target(answer, family):
    result = []
    for name, group in REFERENCE.findall(answer):
        if group == "none":
            continue
        for box in group.split(","):
            x, y, xx, yy = map(int, COORDINATE.findall(box))
            key = "box_2d" if family == "gemma" else "bbox_2d"
            result.append({key: [y,x,yy,xx] if family=="gemma" else [x,y,xx,yy], "label": name})
    return json.dumps(result, separators=(",", ":"))


def parse(raw, tokens, posterior, family):
    match = re.fullmatch(r"\s*(?:```(?:json)?\s*)?(\[.*\])(?:\s*```)?\s*", raw, re.S)
    if not match:
        raise ValueError("Expected a JSON detection array")
    entries = json.loads(match[1])
    spans = []
    cursor = 0
    pieces = [bytes(t["bytes"]).decode("utf8") if t.get("bytes") else t["token"] for t in tokens]
    decoded = "".join(pieces)
    offset = decoded.find(raw)
    if offset < 0:
        raise ValueError("Output tokens differ from decoded JSON")
    for token, piece in zip(tokens, pieces, strict=True):
        end = cursor + len(piece)
        spans.append((cursor-offset, end-offset, token))
        cursor = end
    boxes, ranks, sources = [], [], []
    cursor = match.start(1)+1
    rejected = 0
    for entry in entries:
        while raw[cursor].isspace() or raw[cursor] == ",":
            cursor += 1
        _, length = json.JSONDecoder().raw_decode(raw[cursor:])
        obj = raw[cursor:cursor+length]
        begin, cursor = cursor, cursor+length
        try:
            key = "box_2d" if family == "gemma" else "bbox_2d"
            coords = entry[key]
            if len(coords)!=4 or any(type(n) is not int for n in coords):
                raise ValueError("Expected four integer coordinates")
            if family == "gemma":
                coords = [coords[i] for i in (1,0,3,2)]
            box = box_row(entry["label"], coords, .5)
            xy = re.search(rf'"{key}"\s*:\s*\[([^\]]+)\]', obj)
            label = re.search(r'"label"\s*:\s*"([^"]+)"', obj)
            def confidence(field):
                selected = [t["logprob"] for a,b,t in spans if a < begin+field.end(1)
                            and b > begin+field.start(1) and re.search(r"\w", t["token"])]
                if not selected:
                    raise ValueError("Missing field log probabilities")
                return math.exp(min(0.,sum(selected)/len(selected)))
            rank = confidence(xy)*confidence(label)
            first = next(t for a,b,t in spans if a <= begin < b)
            stop_mass = sum(math.exp(t["logprob"]) for t in first.get("top_logprobs", [])
                            if t["token"].strip().startswith(("]", "[]")))
        except (KeyError, ValueError, TypeError, AttributeError, StopIteration):
            rejected += 1
            continue
        boxes.append(box)
        ranks.append(rank)
        sources.append("coordinate_and_label_logprob")
        if posterior is not None:
            posterior["presence"].append(max(0., 1.-stop_mass))
            posterior["expected_boxes"].append(box.copy())
    return boxes, sources, ranks, rejected
