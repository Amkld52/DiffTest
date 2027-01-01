# Model file integrity

A download that stops half way can leave a file that still loads, or fails
later in confusing ways. DiffTest now checks that every model file is complete
and is exactly the file the model repository published.

## How

- **`difftest/integrity.py`**:
  - `verify(path, sha256, size)` raises `IntegrityError` for a missing,
    truncated (size checked first, so a short file is caught without hashing)
    or corrupt file.
  - `expected_file(repo, file)` asks the Hub for the exact commit, size and
    SHA-256 that the repository publishes (Git LFS metadata).
  - `download(...)` uses `huggingface_hub`, which resumes interrupted
    downloads, and then verifies; it fails loudly instead of returning a bad
    file.
- **The manifest, `docs/figures/model_files.json`**, holds those values for
  every GGUF used, so checking works offline and from a fresh clone.
  `python scripts/verify_models.py --fetch` rebuilds it.
- **`python scripts/get_gguf.py FILE`** downloads one file from the manifest
  at its pinned commit and checks it; a wrong file on disk is downloaded
  again. `--list` shows the files.
- **`python scripts/verify_models.py`** verifies every GGUF in `models/`
  against the manifest. It also checks the HF safetensors in the Hugging
  Face cache, where each large file is stored under its own SHA-256, so its
  content must hash to that name. It exits 1 on any problem.
- **`scripts/collect_runs.py`** already hashes each GGUF to record which file
  produced a run. It now compares that hash with the manifest and stops with
  `IntegrityError` if a listed file does not match. Choice (conservative): a
  GGUF that is not in the manifest (for example a user's own file) cannot be
  checked; it is used with a printed warning rather than refused.

## Files checked

<!-- table: model_files -->
| repo | file | commit | bytes | SHA-256 (start) |
|---|---|---|---|---|
| Qwen/Qwen2.5-0.5B-Instruct-GGUF | qwen2.5-0.5b-instruct-q8_0.gguf | 9217f5d | 675710816 | ca59ca7f13d0e15a… |
| Qwen/Qwen2.5-0.5B-Instruct-GGUF | qwen2.5-0.5b-instruct-fp16.gguf | 9217f5d | 1266425696 | 8e0ae26000627ed6… |
| Qwen/Qwen2.5-0.5B-Instruct-GGUF | qwen2.5-0.5b-instruct-q6_k.gguf | 9217f5d | 650379104 | 2f82233630c349cc… |
| Qwen/Qwen2.5-0.5B-Instruct-GGUF | qwen2.5-0.5b-instruct-q5_k_m.gguf | 9217f5d | 522186592 | 041474553fcabfc2… |
| Qwen/Qwen2.5-0.5B-Instruct-GGUF | qwen2.5-0.5b-instruct-q4_k_m.gguf | 9217f5d | 491400032 | 74a4da8c9fdbcd15… |
| Qwen/Qwen2.5-1.5B-Instruct-GGUF | qwen2.5-1.5b-instruct-q8_0.gguf | 91cad51 | 1894532128 | d7efb072e7724d25… |
| HuggingFaceTB/SmolLM2-360M-Instruct-GGUF | smollm2-360m-instruct-q8_0.gguf | 593b5a2 | 386404992 | 48ab3034d0dd401f… |
| bartowski/SmolLM2-360M-Instruct-GGUF | SmolLM2-360M-Instruct-f16.gguf | 7be6f65 | 725553792 | 7d23be4097d67c5c… |
| bartowski/SmolLM2-360M-Instruct-GGUF | SmolLM2-360M-Instruct-Q6_K.gguf | 7be6f65 | 367358880 | 4191cf8af5fa2c6d… |
| bartowski/SmolLM2-360M-Instruct-GGUF | SmolLM2-360M-Instruct-Q5_K_M.gguf | 7be6f65 | 289944480 | 5fa72b081370dbfc… |
| bartowski/SmolLM2-360M-Instruct-GGUF | SmolLM2-360M-Instruct-Q4_K_M.gguf | 7be6f65 | 270590880 | 2fa3f013dcdd7b99… |
| ibm-granite/granite-4.0-350m-GGUF | granite-4.0-350m-Q8_0.gguf | e9eb710 | 378138016 | 9595dafb4ed15aa0… |
| ibm-granite/granite-4.0-350m-GGUF | granite-4.0-350m-bf16.gguf | e9eb710 | 708439456 | 431e956cac90a7e4… |
| ibm-granite/granite-4.0-350m-GGUF | granite-4.0-350m-Q6_K.gguf | e9eb710 | 292810144 | c6ece437ba9f0cfb… |
| ibm-granite/granite-4.0-350m-GGUF | granite-4.0-350m-Q5_K_M.gguf | e9eb710 | 264052128 | 4beb551386f90e78… |
| ibm-granite/granite-4.0-350m-GGUF | granite-4.0-350m-Q4_K_M.gguf | e9eb710 | 236985760 | 771c588a49607f27… |
| mradermacher/pythia-410m-GGUF | pythia-410m.Q8_0.gguf | 29569dd | 433397664 | 648402e5d816f487… |
| mradermacher/pythia-410m-GGUF | pythia-410m.f16.gguf | 29569dd | 813096864 | 77d1b39f63da355f… |
| mradermacher/pythia-410m-GGUF | pythia-410m.Q6_K.gguf | 29569dd | 335308704 | 1d1c7a51fd931e1f… |
| mradermacher/pythia-410m-GGUF | pythia-410m.Q5_K_M.gguf | 29569dd | 305071008 | bc1247ca4dd4dc32… |
| mradermacher/pythia-410m-GGUF | pythia-410m.Q4_K_M.gguf | 29569dd | 266584992 | 37e4d5a652c16ab1… |
| mradermacher/gpt2-medium-GGUF | gpt2-medium.Q8_0.gguf | 3b9897d | 437487744 | 67a3af2b5e93e900… |
| mradermacher/gpt2-medium-GGUF | gpt2-medium.f16.gguf | 3b9897d | 817096704 | cb45fff72fa19d28… |
| mradermacher/gpt2-medium-GGUF | gpt2-medium.Q6_K.gguf | 3b9897d | 339422144 | a6ca5f4f76847d87… |
| mradermacher/gpt2-medium-GGUF | gpt2-medium.Q5_K_M.gguf | 3b9897d | 309190816 | 7412c3b31db65058… |
| mradermacher/gpt2-medium-GGUF | gpt2-medium.Q4_K_M.gguf | 3b9897d | 270710816 | e17361859dbb9dec… |
| h2oai/h2o-danube3-500m-chat-GGUF | h2o-danube3-500m-chat-Q8_0.gguf | 73d3068 | 546566304 | 585cb770ecfb48c7… |
<!-- /table -->

All of these, and the HF safetensors of the seven models, verified on this
machine (`python scripts/verify_models.py`, exit 0).

## Why this was added

A download job in this project was killed by a time limit half way through,
but reported success, because the exit code came from the last command in a
shell pipeline. Several files were missing; they were downloaded again. The
files that had been written were complete, because `huggingface_hub` writes to
a temporary `.incomplete` file and renames it only when done. The check above
makes sure a bad file cannot reach a result either way.
