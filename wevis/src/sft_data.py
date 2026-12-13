"""Create the fixed native grounding targets using only the official Train2000 split."""
import argparse
from pathlib import Path

from compare_vlm import heldout, write_json
from data import CLASS_NAMES, _read_labels


def prompt_for(names):
    return "Locate all the instances that match the following description: " + ". ".join(names) + "."


def ordered_query(answer, rng):
    groups = dict(zip(CLASS_NAMES, answer.split(", "), strict=True))
    names = list(CLASS_NAMES)
    rng.shuffle(names)
    if rng.random() < .5:
        names = names[:rng.choice((3, 4))]
    return prompt_for(names), ", ".join(groups[name] for name in names)


def format_boxes(rows):
    grouped = [[] for _ in CLASS_NAMES]
    for cls, x, y, w, h in rows:
        x1, y1, x2, y2 = (round(1000*v) for v in (x-w/2, y-h/2, x+w/2, y+h/2))
        x1, y1 = min(999, max(0, x1)), min(999, max(0, y1))
        x2, y2 = min(1000, max(x1+1, x2)), min(1000, max(y1+1, y2))
        grouped[int(cls)].append((x1, y1, x2, y2))
    output = []
    for name, rows in zip(CLASS_NAMES, grouped, strict=True):
        boxes = ",".join("".join(f"<{v}>" for v in box) for box in sorted(rows))
        output.append(f"<ref>{name}</ref><box>{boxes or 'none'}</box>")
    return ", ".join(output)


def build(output):
    held, data = heldout()
    val = set(held)
    train = sorted(data.keys()-val)
    if len(train) != 1600:
        raise ValueError("Expected 1600 training triplets")
    for names, split in ((train, "train"), (held, "val")):
        rows = []
        for name in names:
            *images, label = data[name]
            rows.append(dict(name=name, images=[p.as_posix() for p in images],
                             answer=format_boxes(_read_labels(label).tolist())))
        write_json(output / f"{split}.json", rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("output", type=Path)
    build(cli.parse_args().output)
