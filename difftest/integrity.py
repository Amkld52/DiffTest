"""Make sure a downloaded model file is complete and is the file the repo published.

A download that stops half way can leave a file that still loads, or fails
in confusing ways later. Here every model file is checked against what the
model repository publishes for it: its size (a truncated file is caught
cheaply) and its SHA-256.

    expected = expected_file(repo, filename, revision)    # from the Hub, once
    verify(path, expected["sha256"], expected["size"])    # raises if wrong
    path = download(repo, filename, "models", revision)   # resumes, then verifies

The expected values for the files DiffTest uses are kept in a manifest
(docs/figures/model_files.json, written by scripts/verify_models.py), so
verification also works offline.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


class IntegrityError(Exception):
    """A model file is incomplete or not the file the repo published."""


def sha256(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def verify(path: str | Path, expected_sha256: str, expected_size: int | None = None) -> None:
    """Raise IntegrityError unless the file exists with the expected size and hash."""
    path = Path(path)
    if not path.exists():
        raise IntegrityError(f"{path}: file not found")
    size = path.stat().st_size
    if expected_size is not None and size != expected_size:
        raise IntegrityError(f"{path}: {size} bytes, expected {expected_size} "
                             f"({'truncated: incomplete download' if size < expected_size else 'too large'})")
    actual = sha256(path)
    if actual != expected_sha256:
        raise IntegrityError(f"{path}: SHA-256 {actual[:16]}..., expected "
                             f"{expected_sha256[:16]}... (corrupt or a different file)")


def expected_file(repo: str, filename: str, revision: str | None = None) -> dict:
    """What the Hub publishes for a file: exact commit, size and SHA-256.
    Large files are stored with Git LFS, whose metadata holds the SHA-256."""
    from huggingface_hub import HfApi
    info = HfApi().model_info(repo, revision=revision, files_metadata=True)
    for f in info.siblings:
        if f.rfilename == filename:
            if f.lfs is None:
                raise IntegrityError(f"{repo}/{filename}: no LFS hash published")
            return {"repo": repo, "file": filename, "revision": info.sha,
                    "size": f.lfs.size, "sha256": f.lfs.sha256}
    raise IntegrityError(f"{repo}@{revision or 'main'}: no file {filename}")


def download(repo: str, filename: str, local_dir: str | Path, revision: str | None = None,
             expected: dict | None = None, _hub_download=None) -> Path:
    """Download (resuming a partial download) and verify; raise if anything is wrong.
    `expected` defaults to what the Hub publishes for that revision."""
    if _hub_download is None:
        from huggingface_hub import hf_hub_download as _hub_download
    expected = expected or expected_file(repo, filename, revision)
    path = Path(_hub_download(repo, filename, local_dir=str(local_dir),
                              revision=expected["revision"]))
    verify(path, expected["sha256"], expected["size"])
    return path


MANIFEST = Path("docs/figures/model_files.json")


def check_listed(path: str | Path, actual_sha256: str, manifest: str | Path = MANIFEST) -> bool:
    """Compare a file's already-computed SHA-256 with the manifest entry for its
    name. True if listed and matching; False if the file is not listed (it
    cannot be checked); raises IntegrityError if listed and different."""
    manifest = Path(manifest)
    if not manifest.exists():
        return False
    for entry in json.loads(manifest.read_text(encoding="utf-8")):
        if entry["file"] == Path(path).name:
            if entry["sha256"] != actual_sha256:
                raise IntegrityError(f"{path}: SHA-256 {actual_sha256[:16]}... does not match "
                                     f"{entry['repo']}@{entry['revision'][:7]} "
                                     f"({entry['sha256'][:16]}...): incomplete or wrong file")
            return True
    return False
