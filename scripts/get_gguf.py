"""Download one GGUF file listed in the manifest, at its pinned commit, and
check it (size and SHA-256).

  python scripts/get_gguf.py smollm2-360m-instruct-q8_0.gguf
  python scripts/get_gguf.py --list        every file the manifest knows

The manifest, docs/figures/model_files.json, holds the exact commit, size and
SHA-256 of every GGUF used in DiffTest. A correct file already in models/ is
kept; a wrong or partial one is downloaded again. Exits 1 if the file is not
in the manifest or still does not match after downloading.
"""
import argparse
import json
import sys
from functools import partial
from pathlib import Path

from difftest.integrity import IntegrityError, download, verify

MANIFEST = Path("docs/figures/model_files.json")
MODELS_DIR = Path("models")


def entries(manifest=MANIFEST):
    return json.loads(Path(manifest).read_text(encoding="utf-8"))


def get(file_name, models_dir=MODELS_DIR, manifest=MANIFEST, _hub_download=None):
    """Path of the verified file, downloading it first if needed."""
    found = [e for e in entries(manifest) if e["file"] == file_name]
    if not found:
        sys.exit(f"{file_name} is not in {manifest} (see --list)")
    e = found[0]
    path = Path(models_dir) / file_name
    try:
        verify(path, e["sha256"], e["size"])  # already there and correct
        print(f"{path}: already present, size and SHA-256 match")
        return path
    except IntegrityError:
        pass  # missing, partial or different: download it
    if _hub_download is None:
        from huggingface_hub import hf_hub_download
        # a wrong file already on disk must be replaced, not trusted
        _hub_download = partial(hf_hub_download, force_download=path.exists())
    print(f"downloading {e['repo']}/{file_name} at commit {e['revision'][:7]} ({e['size'] / 1e6:.0f} MB)")
    try:
        # download() verifies the result and raises if it does not match
        path = download(e["repo"], file_name, models_dir, e["revision"], expected=e,
                        _hub_download=_hub_download)
    except IntegrityError as err:
        sys.exit(f"{file_name}: {err}")
    print(f"{path}: size and SHA-256 match")
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("file", nargs="?", help="GGUF file name, as in the manifest")
    parser.add_argument("--list", action="store_true", help="list the files in the manifest")
    args = parser.parse_args(argv)
    if args.list:
        for e in entries():
            print(f"{e['file']:45s} {e['repo']}  {e['size'] / 1e6:.0f} MB")
        return
    if not args.file:
        parser.error("give a file name, or --list")
    get(args.file)


if __name__ == "__main__":
    main()
