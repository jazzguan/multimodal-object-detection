"""Rebuild a CP21b checkpoint on CPU, checking every tensor against the trained model."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parent
BASE_SHA = "002c3ac0783af7c86dc28b282c84dd4bcd0c29dcb3b5e0d584492fe3212acb4a"
WEIGHTS = {
    "fold0": "b675c00b1a19905dba10b05c4fdea72efcaae05f4e837dde358c79134ec19ef4",
    "full": "82f02024e544245c0e2dd0d1e9ff5d4eb726d50b321198919b04c5ccdc739899",
}
CONFIG = ("config.json", "generation_config.json", "processor_config.json",
          "tokenizer_config.json", "tokenizer.json", "chat_template.jinja")


def check(path, expected):
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    if h.hexdigest() != expected:
        raise ValueError(f"Unexpected SHA-256: {path}")


def tensor_hash(tensor):
    return hashlib.sha256(tensor.contiguous().view(torch.uint8).numpy()).hexdigest()


def restore(name, original, adapter, keys):
    if name.startswith("model.visual.") and "merger" in name:
        return adapter.get_tensor(name).bfloat16()
    prefix = name.removesuffix(".weight")
    if prefix + ".lora_A.weight" not in keys:
        return original
    a = adapter.get_tensor(prefix + ".lora_A.weight")
    b = adapter.get_tensor(prefix + ".lora_B.weight")
    # Fixed accumulation order makes the reference rounding patch portable across CPUs.
    delta = torch.zeros(original.shape, dtype=torch.float32)
    for j in range(16):
        delta.add_(b[:, j, None] * a[j])
    merged = (original.float() + 2 * delta).bfloat16()
    if prefix + ".round_index" in keys:
        idx = adapter.get_tensor(prefix + ".round_index").long()
        merged.view(-1)[idx] = adapter.get_tensor(prefix + ".round_value")
    return merged


def verify(model_file, reference):
    with safe_open(model_file, framework="pt", device="cpu") as model:
        if set(model.keys()) != reference.keys():
            raise ValueError("Model key mismatch")
        for name in model.keys():
            if tensor_hash(model.get_tensor(name)) != reference[name]:
                raise ValueError(f"Tensor mismatch: {name}")


def rebuild(base, stage, weights, output):
    reference = json.loads((ROOT / (stage + ".hashes.json")).read_bytes())
    if output is not None and output.exists():
        raise FileExistsError(output)
    if len(reference) != 714:
        raise ValueError("Incomplete reference")
    check(weights, WEIGHTS[stage])
    check(base / "model.safetensors", BASE_SHA)
    with safe_open(base / "model.safetensors", framework="pt", device="cpu") as model, \
            safe_open(weights, framework="pt", device="cpu") as adapter:
        keys = set(adapter.keys())
        if adapter.metadata()["stage"] != stage or set(model.keys()) != reference.keys():
            raise ValueError("Incompatible base or stage")
        result = {}
        for name in model.keys():
            t = restore(name, model.get_tensor(name), adapter, keys)
            if tensor_hash(t) != reference[name]:
                raise ValueError(f"Reconstruction mismatch: {name}")
            if output is not None:
                result[name] = t
        print(f"{stage}: verified {len(reference)} tensors against training output", flush=True)
        if output is None:
            return
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as work:
            dest = Path(work) / "model"
            dest.mkdir()
            for f in CONFIG:
                shutil.copyfile(ROOT / f, dest / f)
            save_file(result, dest / "model.safetensors", metadata={"format": "pt"})
            verify(dest / "model.safetensors", reference)
            dest.rename(output)
    print(f"Saved verified model to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--stage", choices=WEIGHTS, required=True)
    parser.add_argument("--weights", type=Path, help="Defaults to cp21b-STAGE.safetensors next to this script")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--output", type=Path, help="New Hugging Face model directory")
    group.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    rebuild(args.base, args.stage, args.weights or ROOT / f"cp21b-{args.stage}.safetensors", args.output)
