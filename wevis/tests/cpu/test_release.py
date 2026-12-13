"""Exercise the same CPU replay that a teammate runs from a clean checkout."""
from hashlib import sha256
from zipfile import ZipFile

import pytest

from replay_release import load_predictions, replay


def test_released_submissions(tmp_path):
    # Reference hashes cover the historical names and file contents, independent of zlib.
    replay(tmp_path)
    for number, boxes, expected in (
        (44, 11535, "5f663af13a0c00261f586001123b3ace19b28cad54e5be9d4b38c107c224f7af"),
        (47, 38923, "5622ef6d26bf696044aa996756d662f44ea872230cffa70747f648d116541b74"),
    ):
        digest = sha256()
        count = 0
        with ZipFile(tmp_path / str(number) / "results.zip") as archive:
            names = archive.namelist()
            assert len(names) == len(set(names)) == 1000
            for name in sorted(names):
                assert name.endswith(".txt") and "/" not in name
                data = archive.read(name)
                digest.update(name.encode() + b"\0" + data + b"\0")
                count += len(data.splitlines())
        assert count == boxes
        assert digest.hexdigest() == expected


def test_corrupt_source_rejected_before_decompression(tmp_path):
    (tmp_path / "teammate.json.gz").write_bytes(b"truncated")
    with pytest.raises(ValueError, match="Checksum mismatch: teammate"):
        load_predictions(tmp_path, {"teammate": "0" * 64}, {})
