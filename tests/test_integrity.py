"""Tests for difftest/integrity.py: truncated, corrupt and correct files."""
import hashlib
import json
import sys
from pathlib import Path

import pytest

from difftest.integrity import IntegrityError, check_listed, download, verify

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))  # for get_gguf

DATA = b"model weights " * 1000
GOOD = hashlib.sha256(DATA).hexdigest()


@pytest.fixture
def good_file(tmp_path):
    path = tmp_path / "m.gguf"
    path.write_bytes(DATA)
    return path


def test_complete_file_passes(good_file):
    verify(good_file, GOOD, len(DATA))


def test_truncated_file_is_refused(tmp_path):
    path = tmp_path / "m.gguf"
    path.write_bytes(DATA[: len(DATA) // 2])            # a download that stopped half way
    with pytest.raises(IntegrityError, match="truncated"):
        verify(path, GOOD, len(DATA))


def test_same_size_but_corrupt_file_is_refused(tmp_path):
    path = tmp_path / "m.gguf"
    path.write_bytes(DATA[:-1] + b"X")
    with pytest.raises(IntegrityError, match="SHA-256"):
        verify(path, GOOD, len(DATA))


def test_missing_file_is_refused(tmp_path):
    with pytest.raises(IntegrityError, match="not found"):
        verify(tmp_path / "none.gguf", GOOD, len(DATA))


def test_download_fails_loudly_on_a_truncated_result(tmp_path):
    # A downloader that "succeeds" but leaves half a file must not be trusted.
    def fake_hub_download(repo, filename, local_dir, revision):
        path = tmp_path / filename
        path.write_bytes(DATA[:100])
        return str(path)
    expected = {"revision": "abc", "sha256": GOOD, "size": len(DATA)}
    with pytest.raises(IntegrityError, match="truncated"):
        download("r/x", "m.gguf", tmp_path, expected=expected, _hub_download=fake_hub_download)


def test_download_returns_the_path_when_verified(tmp_path):
    def fake_hub_download(repo, filename, local_dir, revision):
        path = tmp_path / filename
        path.write_bytes(DATA)
        return str(path)
    expected = {"revision": "abc", "sha256": GOOD, "size": len(DATA)}
    assert download("r/x", "m.gguf", tmp_path, expected=expected,
                    _hub_download=fake_hub_download).read_bytes() == DATA


def test_manifest_check(tmp_path):
    manifest = tmp_path / "files.json"
    manifest.write_text(json.dumps([{"repo": "r/x", "file": "m.gguf", "revision": "abcdef0",
                                     "size": len(DATA), "sha256": GOOD}]))
    assert check_listed("models/m.gguf", GOOD, manifest) is True
    assert check_listed("models/other.gguf", "0" * 64, manifest) is False   # not listed
    with pytest.raises(IntegrityError, match="incomplete or wrong file"):
        check_listed("models/m.gguf", "0" * 64, manifest)
    assert check_listed("models/m.gguf", GOOD, tmp_path / "none.json") is False


# ---- scripts/get_gguf.py: one manifest file, downloaded and checked

def _manifest(tmp_path, content):
    entry = {"repo": "r/r", "file": "m.gguf", "revision": "c" * 40, "size": len(content),
             "sha256": hashlib.sha256(content).hexdigest()}
    (tmp_path / "manifest.json").write_text(json.dumps([entry]))
    return tmp_path / "manifest.json"


def test_get_gguf_keeps_a_correct_file_and_downloads_a_missing_one(tmp_path):
    import get_gguf
    manifest = _manifest(tmp_path, b"weights")
    calls = []

    def fake(repo, name, local_dir, revision):
        calls.append((repo, name, revision))
        (Path(local_dir) / name).write_bytes(b"weights")
        return str(Path(local_dir) / name)
    models = tmp_path / "models"
    models.mkdir()
    assert get_gguf.get("m.gguf", models, manifest, _hub_download=fake).read_bytes() == b"weights"
    assert calls == [("r/r", "m.gguf", "c" * 40)]  # at the pinned commit
    get_gguf.get("m.gguf", models, manifest, _hub_download=fake)
    assert len(calls) == 1  # correct file kept, not downloaded again


def test_get_gguf_stops_on_a_bad_download_or_an_unknown_file(tmp_path):
    import get_gguf
    manifest = _manifest(tmp_path, b"weights")

    def bad(repo, name, local_dir, revision):
        (Path(local_dir) / name).write_bytes(b"other!!")
        return str(Path(local_dir) / name)
    with pytest.raises(SystemExit, match="m.gguf"):
        get_gguf.get("m.gguf", tmp_path, manifest, _hub_download=bad)
    with pytest.raises(SystemExit, match="not in"):
        get_gguf.get("nope.gguf", tmp_path, manifest, _hub_download=bad)
