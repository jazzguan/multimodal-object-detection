"""Evaluate or package WeVisOne predictions from a loopback-only inference server."""
import argparse
import json
import math
import os
import re
import time
import urllib.error
import urllib.request
from statistics import mean, median
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import torch

from data import CLASS_NAMES, _read_labels
from main import atomic_output, open_dataset
from metrics import evaluate_map
from vision_pilot import encode_images, load_views


PROMPT = "Locate all the instances that match the following description: " + ". ".join(CLASS_NAMES) + "."
MAX_TOKENS = 1280
REPETITION_PENALTY = 1.08

REFERENCE = re.compile(
    r"<ref>(.*?)</ref>\s*<box>(.*?)(?=</box>|<ref>|$)", re.DOTALL | re.IGNORECASE
)
COORDINATE = re.compile(r"<(\d{1,4})>")
ALIASES = {"chair": "seat", "bench": "seat", "bike": "bicycle", "drone": "uav",
           "garbage bin": "garbage can", "trash can": "garbage can", "lamp": "light"}


def class_number(value):
    if isinstance(value, str):
        value = value.strip().lower()
        value = int(value) if value.isdecimal() else CLASS_NAMES.index(ALIASES.get(value, value))
    if isinstance(value, bool) or value not in range(len(CLASS_NAMES)):
        raise ValueError("invalid class")
    return int(value)


def box_row(label, xyxy, score):
    x1, y1, x2, y2 = map(float, xyxy)
    if not (0 <= x1 < x2 <= 1000 and 0 <= y1 < y2 <= 1000):
        raise ValueError("invalid coordinates")
    score = float(score) if score is not None else 0.5
    if not 0 <= score <= 1:
        raise ValueError("invalid confidence")
    return [class_number(label), (x1+x2)/2000, (y1+y2)/2000,
            (x2-x1)/1000, (y2-y1)/1000, score]


def token_distribution(token):
    # The sampled token can also appear in top_logprobs. Distinct spellings
    # (e.g. comma and space-comma) contribute disjoint probability mass.
    exact = {o["token"]: math.exp(min(0., o["logprob"])) for o in [*token["top_logprobs"], token]}
    options = {}
    for text, probability in exact.items():
        key = text.strip()
        options[key] = options.get(key, 0.) + probability
    return options


def coordinate_options(token):
    options = token_distribution(token)
    coords = [(int(m[1]), prob) for text, prob in options.items()
              if (m := COORDINATE.fullmatch(text)) and int(m[1]) <= 1000]
    mass = sum(p for _, p in coords)
    expected = sum(x * p for x, p in coords) / mass if mass else None
    probabilities = [(x, p/mass) for x, p in coords if p > 0]
    entropy = -sum(p * math.log(p) for _, p in probabilities)
    deviation = math.sqrt(sum(p * (x-expected)**2 for x, p in probabilities))
    return expected, 1. - options.get("none", 0.), entropy, deviation


def parse_wevis(raw, tokens, posterior=None):
    # These checkpoints emit dedicated coordinate tokens. A box-token probability is
    # a ranking proxy, not a stated detection confidence. Keep the two scores distinct.
    token_coords = []
    for token in tokens:
        match = COORDINATE.fullmatch(token["token"].strip())
        if match:
            token_coords.append((match[0], token["logprob"]))
    spans = list(COORDINATE.finditer(raw))
    logp = {}
    if [m[0] for m in spans] == [v for v, _ in token_coords]:
        logp = {m.start(): p for m, (_, p) in zip(spans, token_coords)}
    alternatives = {}
    if posterior is not None:
        if len(logp) != len(spans):
            raise ValueError("Posterior coordinate tokens differ from generated text")
        coordinate_tokens = [t for t in tokens if COORDINATE.fullmatch(t["token"].strip())]
        alternatives = {m.start(): coordinate_options(t) for m, t in zip(spans, coordinate_tokens)}
        previous = None
        separators = {}
        for token in tokens:
            value = token["token"].strip()
            if value == ",":
                distribution = token_distribution(token)
                previous = distribution[","] / (distribution[","] + distribution.get("</box>", 0.))
            elif COORDINATE.fullmatch(value):
                separators[len(separators)] = previous
                previous = None
            elif value:
                previous = None
        continuation = {m.start(): separators[i] for i, m in enumerate(spans)}
        for field in ("box_presence", "continuation", "coordinate_entropy", "coordinate_std"):
            posterior[field] = []
    boxes, sources, ranks, rejected = [], [], [], 0
    groups = list(REFERENCE.finditer(raw))
    if not groups and raw.strip().strip(".").lower() not in {"none","[]","no objects","no objects found"}:
        raise ValueError("unrecognized WeVisOne output")
    for group in groups:
        existence = None
        for segment in re.finditer(r"[^,]+", group[2]):
            coords = list(COORDINATE.finditer(group[2], *segment.span()))
            rejected += int(len(coords) % 4 != 0)
            for i in range(0, len(coords)-3, 4):
                values = coords[i:i+4]
                try:
                    if posterior is not None:
                        pos = group.start(2) + values[0].start()
                        probability = continuation[pos]
                        if existence is None:
                            existence = alternatives[pos][1]
                        elif probability is not None:
                            existence *= probability
                    box = box_row(group[1], [m[1] for m in values], None)
                except (ValueError, TypeError):
                    rejected += 1
                    continue
                probs = [logp.get(group.start(2)+m.start()) for m in values]
                has_proxy = all(p is not None and math.isfinite(p) for p in probs)
                if posterior is not None:
                    positions = [group.start(2) + m.start() for m in values]
                    estimate = [alternatives[pos][0] for pos in positions]
                    try:
                        expected = box_row(group[1], estimate, None)
                    except (ValueError, TypeError):
                        expected = box.copy()
                        posterior["fallback_boxes"] += 1
                    first = COORDINATE.search(group[2])
                    if group[2][:first.start()].strip():
                        raise ValueError("Unexpected text before first box coordinate")
                    posterior["expected_boxes"].append(expected)
                    posterior["box_presence"].append(existence)
                    posterior["continuation"].append(probability)
                    posterior["coordinate_entropy"].append([alternatives[p][2] for p in positions])
                    posterior["coordinate_std"].append([alternatives[p][3] for p in positions])
                    posterior["presence"].append(alternatives[group.start(2) + first.start()][1])
                boxes.append(box)
                sources.append("coordinate_logprob" if has_proxy else "fallback")
                ranks.append(min(1.0, math.exp(sum(probs)/4)) if has_proxy else 0.5)
    return boxes, sources, ranks, rejected


def get_prediction(key, name, paths, port, max_tokens, penalty, stop, edge, color, mirror, joint, top_logprobs=0, text=PROMPT, sensor_edge=None, crop=None, upscale_crop=False, *, packed=False, trace_retries=False):
    if packed:
        from packed_cp16b import packed_prompt, packed_views
        views = packed_views(paths[:3], edge, sensor_edge)
        text = packed_prompt(text)
    else:
        views = load_views(paths[:3], edge, sensor_edge, crop, upscale_crop)
    if mirror:
        from PIL import ImageOps
        views = [ImageOps.mirror(im) for im in views]
    if color:
        from augment_wevis import pseudocolor
        views = pseudocolor(views)
    content = encode_images(views) + [{"type": "text", "text": text}]
    payload = {"model": key, "temperature": 0, "max_tokens": max_tokens, "repetition_penalty": penalty, "seed": 42,
               "messages": [{"role": "user", "content": content}],
               "chat_template_kwargs": {"enable_thinking": False}}
    payload.update(logprobs=True, top_logprobs=top_logprobs, skip_special_tokens=False,
                   spaces_between_special_tokens=False, stop=stop)
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    request = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                     headers={"Content-Type":"application/json"})
    start = time.monotonic()
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=900) as response:
                reply = json.load(response)
            break
        except urllib.error.HTTPError as exc:
            reason = exc.read(2200).decode(errors="replace")
            if exc.code < 500 or attempt == 2:
                raise RuntimeError(f"HTTP {exc.code}: {reason}") from exc
        except (OSError, TimeoutError):
            if attempt == 2:
                raise
        time.sleep(2**attempt)
    choice = reply["choices"][0]
    raw = (choice["message"].get("content") or "").strip()
    posterior = dict(expected_boxes=[], presence=[], fallback_boxes=0) if top_logprobs else None
    boxes, sources, ranks, rejected, error = [], [], [], 0, None
    try:
        if choice["finish_reason"] not in {"stop", "length"}:
            raise ValueError(f"incomplete: {choice['finish_reason']}")
        tokens = (choice.get("logprobs") or {}).get("content") or []
        boxes, sources, ranks, rejected = parse_wevis(raw, tokens, posterior)
    except (ValueError, TypeError, KeyError) as exc:
        error = str(exc)
    extras = {"posterior": posterior} if top_logprobs else {}
    if packed or trace_retries:
        extras.update(prompt_tokens=reply["usage"]["prompt_tokens"], http_retries=attempt)
    if joint and not error:
        from label_scores import reference_scores
        extras["reference_scores"] = reference_scores(raw,tokens)
        if len(extras["reference_scores"]) != len(boxes):
            raise ValueError("Class-score and box alignment differs")
    if mirror:
        for box in boxes + (posterior["expected_boxes"] if posterior else []):
            box[1] = 1-box[1]
    return dict(**extras, name=name, raw=raw, predictions=boxes, score_sources=sources,
                ranking_scores=ranks, rejected_rows=rejected, parse_error=error,
                finish_reason=choice["finish_reason"], seconds=round(time.monotonic()-start, 3))


def write_json(path, data):
    with atomic_output(path) as temp:
        Path(temp).write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf8")


def heldout():
    fold = os.environ.get("WEVIS_FOLD_DATA")
    if fold:
        dataset = open_dataset(Path("data/Train2000"),640,labeled=True)
        data = dict(zip(dataset.names,dataset.samples))
        train,val = ([r["name"] for r in json.loads((Path(fold)/(split+".json")).read_text())]
                     for split in ("train","val"))
        if len(val)!=400 or len(train)!=1600 or set(val)&set(train) or set(val+train)!=set(data):
            raise ValueError("Invalid grouped fold partition")
        return val,data
    def names_in(checkpoint):
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        return set(json.loads(state["metadata"])["val_names"])
    names = names_in("runs/quality-balanced/best.pt")
    if len(names) != 400 or names != names_in("runs/detector/best.pt"):
        raise ValueError("Expected the common 400-image validation set")
    original = json.loads(Path("qwen-pilot.json").read_text(encoding="utf8"))
    pilot = [sample["name"] for sample in original["samples"]]
    if len(set(pilot)) != 16 or not set(pilot) <= names:
        raise ValueError("Pilot subset differs from the recorded validation set")
    dataset = open_dataset(Path("data/Train2000"), 640, labeled=True)
    return pilot + sorted(names.difference(pilot)), dict(zip(dataset.names, dataset.samples))


def scores(records, targets, proxy=False):
    predictions = [r["predictions"] for r in records]
    if proxy:
        predictions = []
        for record in records:
            boxes = zip(record["predictions"], record["ranking_scores"], strict=True)
            predictions.append([box[:5] + [score] for box, score in boxes])
    return evaluate_map(predictions, targets)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", default="wevis2")
    cli.add_argument("--port", type=int, default=18571)
    cli.add_argument("--workers", type=int, default=10)
    cli.add_argument("--split", choices=["val", "test", "train-audit"], default="val")
    cli.add_argument("--output", type=Path, required=True, help="Unique directory per checkpoint and recipe")
    cli.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    cli.add_argument("--penalty", type=float, default=REPETITION_PENALTY)
    cli.add_argument("--legacy-stop", action="store_true")
    cli.add_argument("--edge", type=int, default=960)
    cli.add_argument("--sensor-edge", type=int)
    cli.add_argument("--pseudocolor", action="store_true")
    cli.add_argument("--mirror", action="store_true")
    cli.add_argument("--joint", action="store_true")
    cli.add_argument("--top-logprobs", type=int, choices=range(21), default=0)
    cli.add_argument("--classes", type=int, nargs="+", choices=range(12))
    args = cli.parse_args()
    prompt = PROMPT
    if args.classes:
        from sft_data import prompt_for
        prompt = prompt_for([CLASS_NAMES[i] for i in args.classes])
    stop = ["<|im_end|>"] if args.legacy_stop else ["<|im_end|>", "<|endoftext|>"]
    recipe = dict(model=args.model, dtype="bfloat16", prompt=prompt, max_tokens=args.max_tokens,
                  repetition_penalty=args.penalty, stop=stop)
    if args.top_logprobs:
        recipe.update(top_logprobs=args.top_logprobs, posterior_version=3)
    if args.edge != 960 or args.pseudocolor:
        recipe.update(edge=args.edge, pseudocolor=args.pseudocolor)
    if args.sensor_edge is not None:
        recipe.update(sensor_edge=args.sensor_edge)
    if args.mirror or args.joint:
        recipe.update(mirror=args.mirror,joint=args.joint)
    config = args.output / "recipe.json"
    if config.exists() and json.loads(config.read_text()) != recipe:
        raise ValueError("Output directory belongs to a different recipe")
    write_json(config, recipe)
    if args.split != "test":
        names, data = heldout()
        if args.split == "train-audit":
            names = sorted(set(data)-set(names))
            if len(names)!=1600:
                raise ValueError("Incomplete Train1600 training audit")
    else:
        dataset = open_dataset(Path("data/Test1000"), 640, labeled=False)
        names = dataset.names
        if len(names) != 1000:
            raise ValueError("Incomplete Test1000")
        data = dict(zip(names, dataset.samples))
    folder = args.output / args.split
    records_dir = folder / "samples"
    records_dir.mkdir(parents=True, exist_ok=True)
    todo = [name for name in names if not (records_dir/(name+".json")).is_file()]
    print(f"{args.model}: {len(names)-len(todo)}/{len(names)} already evaluated", flush=True)
    started = time.monotonic()
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(get_prediction, args.model, n, data[n], args.port, args.max_tokens,
                               args.penalty, stop, args.edge, args.pseudocolor, args.mirror, args.joint, args.top_logprobs, prompt, args.sensor_edge): n for n in todo}
        try:
            for done, future in enumerate(as_completed(futures), len(names)-len(todo)+1):
                rec = future.result()
                write_json(records_dir/(rec["name"]+".json"), rec)
                if done == 1 or done % 10 == 0 or done == len(names):
                    print(f"{done}/{len(names)} {rec['name']} boxes={len(rec['predictions'])} error={rec['parse_error']}", flush=True)
        finally:
            for future in futures:
                future.cancel()
    wall_seconds = time.monotonic() - started if len(todo) == len(names) else None
    records = [json.loads((records_dir/(n+".json")).read_text(encoding="utf8")) for n in names]
    if args.split == "train-audit":
        return
    if args.split == "test":
        from submission_zip import package
        package(names, records, args.output / "results.zip")
        return
    targets = [_read_labels(data[n][3]) for n in names]
    report = dict(**recipe, count=len(names), workers=args.workers, fresh_run_seconds=wall_seconds,
                  mean_seconds=mean(r["seconds"] for r in records),
                  median_seconds=median(r["seconds"] for r in records),
                  metrics=scores(records, targets, True),
                  parse_errors=sum(r["parse_error"] is not None for r in records),
                  token_limit_replies=sum(r["finish_reason"] == "length" for r in records),
                  rejected_rows=sum(r["rejected_rows"] for r in records),
                  seconds_by_image={r["name"]: r["seconds"] for r in records})
    write_json(args.output/"val-400.json", report)
    print(report["metrics"], flush=True)


if __name__ == "__main__":
    main()
