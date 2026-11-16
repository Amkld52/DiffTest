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
