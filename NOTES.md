# Work notes

Short notes on what changed and why, one section per task.

## Task 2: Dockerfile with pinned versions

**What changed**
- `requirements.txt` (new): the exact version of every package the image
  installs. That includes the packages DiffTest uses directly (torch,
  transformers, llama-cpp-python, ...) and the packages *they* pull in.
- `Dockerfile`: uses an exact Python image (`3.12.16-slim-bookworm`) instead
  of `3.12-slim`, installs everything from `requirements.txt`, and then runs
  `pytest`.
- `.dockerignore` (new): stops Docker copying `models/`, `results/`, `.venv`
  and `.git` into the build.

**Why**
- Reproducibility: with loose versions, building the image next month could
  quietly install a newer torch or transformers. That could change results,
  which is exactly the kind of drift DiffTest is meant to catch.
  With every version pinned, the same image comes out each time.

**Choices worth knowing**
- The image is CPU-only. It uses the `+cpu` build of torch, which is much
  smaller than the GPU build, and it leaves out bitsandbytes because
  int8/int4 need an NVIDIA GPU. A GPU image would need an NVIDIA CUDA base
  image and the NVIDIA container toolkit, so that is left for later.
- Python 3.12 matches CI. Your laptop uses 3.14. I checked that every pinned
  version exists as a ready-built Python 3.12 Linux package, by asking pip to
  resolve the list without installing anything.
- llama-cpp-python is compiled inside the image, so `build-essential` (a C
  compiler) is installed. `GGML_NATIVE=OFF` builds it for a generic CPU, so
  an image built on one machine also runs on another.
- The order of steps is deliberate. Libraries are installed before our code is
  copied in, so Docker can reuse that slow step after code edits.

**Not verified**
- Docker is not installed on this machine, so I could not build the image.
  The first real `docker build -t difftest .` should be checked by hand.
- The apt package (`build-essential`) is not version-pinned; Debian bookworm
  only gets security fixes for it, so drift is small.

## Task 3: Runner tests with tiny models

**What changed**
- `tests/test_runners_tiny.py` (new): 7 tests checking HFRunner and
  LlamaCppRunner on real but tiny models. Most tests run against both runners,
  so pytest counts 11 runs.
  - Hugging Face: `trl-internal-testing/tiny-Qwen2ForCausalLM-2.5`, about 5 MB,
    with the same design and tokenizer as Qwen2.5 but random weights.
  - llama.cpp: `stories260K.gguf` (1 MB) from `ggml-org/tiny-llamas`, the
    toy model llama.cpp uses in its own tests.
- `difftest/runners/hf.py`: `load()` takes a new optional `revision`
  argument (a Hub commit hash). Before this, extra options were silently
  ignored, so there was no way to pin the exact model files.

**What the tests check (the same for both runners)**
- `generate` returns one result per prompt, in the agreed format, with no
  more tokens than asked for.
- Running `generate` twice gives exactly the same tokens (greedy = repeatable).
- `get_logits` returns one finite float32 score per vocabulary entry.
- `generate` and `get_logits` agree: the first generated token is the
  highest-scoring logit. If this ever fails, one of the two methods is
  feeding the model differently, which would make comparisons meaningless.
- HF activations have one entry per layer (plus the embedding layer), and
  picking specific layers works. llama.cpp correctly says "not supported yet".

**Why**
- Before this, nothing tested the runners themselves, only the abstract
  interface. These tests run in about 20 seconds on CPU, with no GPU and
  no big download.
- The answers from these models are nonsense, and that is fine. The tests
  check plumbing, not intelligence.

**Things to know**
- The models are pinned to exact Hub commits and download once into the
  Hugging Face cache (`~/.cache/huggingface`), never into this repo. The
  first run needs internet.
- CI still skips these tests because it doesn't install torch. Running
  them there would mean installing torch in CI (slow) or running them in
  the Docker image.
- One mistake on the way: I first assumed every vocabulary has more than
  1000 tokens. The tiny llama has 512, so the test now compares against the
  model's own vocabulary size, which is a stricter check anyway.
