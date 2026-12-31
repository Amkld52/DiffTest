"""Check that every model file DiffTest uses is complete and the published file.

  python scripts/verify_models.py --fetch   build the manifest from the Hub
                                            (exact commit, size, SHA-256 per file)
  python scripts/verify_models.py           verify the files on disk against it

The manifest (docs/figures/model_files.json) lists every GGUF used, so the
check also works offline and from a fresh clone. It also checks the HF
safetensors in the local Hugging Face cache: the cache stores each large file
under its own SHA-256 as the file name, so its content must hash to that name.

Exits 1 if any file is truncated, corrupt or missing.
"""
import argparse
import json
import sys
from pathlib import Path

from difftest.integrity import IntegrityError, expected_file, sha256, verify

MANIFEST = Path("docs/figures/model_files.json")
MODELS_DIR = Path("models")
GGUF_FILES = {
    "Qwen/Qwen2.5-0.5B-Instruct-GGUF": [
        "qwen2.5-0.5b-instruct-q8_0.gguf", "qwen2.5-0.5b-instruct-fp16.gguf",
        "qwen2.5-0.5b-instruct-q6_k.gguf", "qwen2.5-0.5b-instruct-q5_k_m.gguf",
        "qwen2.5-0.5b-instruct-q4_k_m.gguf"],
    "Qwen/Qwen2.5-1.5B-Instruct-GGUF": ["qwen2.5-1.5b-instruct-q8_0.gguf"],
    "HuggingFaceTB/SmolLM2-360M-Instruct-GGUF": ["smollm2-360m-instruct-q8_0.gguf"],
    "bartowski/SmolLM2-360M-Instruct-GGUF": [
        "SmolLM2-360M-Instruct-f16.gguf", "SmolLM2-360M-Instruct-Q6_K.gguf",
        "SmolLM2-360M-Instruct-Q5_K_M.gguf", "SmolLM2-360M-Instruct-Q4_K_M.gguf"],
    "ibm-granite/granite-4.0-350m-GGUF": [
        "granite-4.0-350m-Q8_0.gguf", "granite-4.0-350m-bf16.gguf", "granite-4.0-350m-Q6_K.gguf",
        "granite-4.0-350m-Q5_K_M.gguf", "granite-4.0-350m-Q4_K_M.gguf"],
    "mradermacher/pythia-410m-GGUF": [
        "pythia-410m.Q8_0.gguf", "pythia-410m.f16.gguf", "pythia-410m.Q6_K.gguf",
        "pythia-410m.Q5_K_M.gguf", "pythia-410m.Q4_K_M.gguf"],
    "mradermacher/gpt2-medium-GGUF": [
        "gpt2-medium.Q8_0.gguf", "gpt2-medium.f16.gguf", "gpt2-medium.Q6_K.gguf",
        "gpt2-medium.Q5_K_M.gguf", "gpt2-medium.Q4_K_M.gguf"],
    "h2oai/h2o-danube3-500m-chat-GGUF": ["h2o-danube3-500m-chat-Q8_0.gguf"],
}
HF_MODELS = ["Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct",
             "HuggingFaceTB/SmolLM2-360M-Instruct", "ibm-granite/granite-4.0-350m",
             "EleutherAI/pythia-410m", "openai-community/gpt2-medium",
             "h2oai/h2o-danube3-500m-chat"]


def fetch():
    """Ask the Hub for each file's exact commit, size and SHA-256."""
    entries = [expected_file(repo, name) for repo, names in GGUF_FILES.items() for name in names]
    MANIFEST.write_text(json.dumps(entries, indent=1), encoding="utf-8")
    print(f"saved {MANIFEST}: {len(entries)} files")


def verify_ggufs():
    problems = []
    for e in json.loads(MANIFEST.read_text(encoding="utf-8")):
        path = MODELS_DIR / e["file"]
        try:
            verify(path, e["sha256"], e["size"])
            print(f"OK       {path}")
        except IntegrityError as err:
            print(f"PROBLEM  {err}")
            problems.append(str(err))
    return problems


def verify_hf_cache():
    """Safetensors in the HF cache: content must hash to the blob's name."""
    from huggingface_hub import scan_cache_dir
    problems = []
    for repo in scan_cache_dir().repos:
        if repo.repo_id not in HF_MODELS:
            continue
        for rev in repo.revisions:
            for f in rev.files:
                if not f.file_name.endswith(".safetensors"):
                    continue
                expected = Path(f.blob_path).name
                actual = sha256(f.blob_path)
                ok = actual == expected
                print(f"{'OK' if ok else 'PROBLEM':<8} {repo.repo_id}/{f.file_name} @ {rev.commit_hash[:7]}")
                if not ok:
                    problems.append(f"{repo.repo_id}/{f.file_name}: content hash does not match")
    return problems


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch", action="store_true", help="rebuild the manifest from the Hub")
    args = parser.parse_args()
    if args.fetch:
        fetch()
        return
    problems = verify_ggufs() + verify_hf_cache()
    if problems:
        sys.exit(f"{len(problems)} file(s) failed verification")
    print("all model files verified")


if __name__ == "__main__":
    main()
