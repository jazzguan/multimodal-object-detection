from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path

import requests

VARIANTS = {
    "1x": (
        "1-yWgeyb3DWMl7lACBNc66_oW7sXjLnZ7",
        "co_deformable_detr_swin_tiny_1x_coco.pth",
    ),
    "3x": (
        "1Z7ZcTxVxMeigikyqovFJ1DwhbRjP5Dqk",
        "co_deformable_detr_swin_tiny_3x_coco.pth",
    ),
}
MODEL_DIR = Path(r"D:\NN\work\external\Co-DETR\models")
MIN_BYTES = 200_000_000


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("variant", choices=sorted(VARIANTS))
    args = parser.parse_args()
    file_id, expected_name = VARIANTS[args.variant]
    out = MODEL_DIR / expected_name
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and out.stat().st_size >= MIN_BYTES:
        print(f"existing={out} bytes={out.stat().st_size} sha256={sha256(out)}", flush=True)
        return

    session = requests.Session()
    response = session.get(
        "https://drive.google.com/uc",
        params={"export": "download", "id": file_id, "confirm": "t"},
        timeout=60,
    )
    response.raise_for_status()
    if expected_name not in response.text:
        raise RuntimeError("Official Drive confirmation page does not name the expected checkpoint")

    action_match = re.search(r'<form id="download-form" action="([^"]+)"', response.text)
    if not action_match:
        raise RuntimeError("Drive download form action not found")
    fields = dict(re.findall(r'<input type="hidden" name="([^"]+)" value="([^"]+)"', response.text))
    if fields.get("id") != file_id or "uuid" not in fields:
        raise RuntimeError(f"Unexpected Drive confirmation fields: {fields}")

    part = out.with_suffix(out.suffix + ".part")
    with session.get(action_match.group(1), params=fields, stream=True, timeout=120) as download:
        download.raise_for_status()
        content_type = download.headers.get("Content-Type", "")
        if "text/html" in content_type:
            raise RuntimeError(f"Drive returned HTML instead of the checkpoint: {download.url}")
        total = int(download.headers.get("Content-Length", "0"))
        written = 0
        next_report = 0.1
        with part.open("wb") as handle:
            for block in download.iter_content(4 * 1024 * 1024):
                if not block:
                    continue
                handle.write(block)
                written += len(block)
                if total and written / total >= next_report:
                    print(f"downloaded={written}/{total} ({written / total:.0%})", flush=True)
                    next_report += 0.1
    if written < MIN_BYTES or (total and written != total):
        raise RuntimeError(f"Incomplete checkpoint: wrote {written}, server length {total}")
    part.replace(out)
    print(f"saved={out} bytes={written} sha256={sha256(out)}", flush=True)


if __name__ == "__main__":
    main()
