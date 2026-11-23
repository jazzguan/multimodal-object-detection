"""Copy a DEIM checkpoint without resolution caches and verify learned tensors."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = args.input.resolve(strict=True)
    output = args.output.resolve()
    if output.exists():
        parser.error("output must be new")
    if not output.parent.is_dir():
        parser.error("output parent must already exist")

    original = torch.load(source, map_location="cpu", weights_only=True)
    transferred = torch.load(source, map_location="cpu", weights_only=True)
    removed = {}
    for scope in ("model", "ema"):
        if scope not in transferred:
            continue
        state = transferred[scope] if scope == "model" else transferred[scope]["module"]
        removed[scope] = {}
        for key in ("decoder.anchors", "decoder.valid_mask"):
            tensor = state.pop(key, None)
            removed[scope][key] = list(tensor.shape) if tensor is not None else "already absent"
    torch.save(transferred, output)

    check = torch.load(output, map_location="cpu", weights_only=True)
    for scope in removed:
        before = original[scope] if scope == "model" else original[scope]["module"]
        after = check[scope] if scope == "model" else check[scope]["module"]
        assert set(after) == set(before) - {"decoder.anchors", "decoder.valid_mask"}
        for key in after:
            assert torch.equal(before[key], after[key]), f"Changed tensor: {scope}.{key}"
    print(json.dumps({
        "source": str(source),
        "source_sha256": sha256(source),
        "output": str(output),
        "output_sha256": sha256(output),
        "last_epoch": original.get("last_epoch"),
        "removed_resolution_caches": removed,
        "learned_tensors_identical": True,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
