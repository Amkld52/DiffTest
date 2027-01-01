# Running the GPU setups on a free GPU (Colab or Kaggle)

> **PARTLY TESTED, NEVER RUN ON A GPU.** Everything that can be checked
> without a GPU was checked (list below). The GPU setups, the CUDA installs
> and the timings have never run. Expect to fix small things the first
> time, and write down what you changed in NOTES.md.

The 129-prompt results cover only the CPU setups; GPU numbers exist only for
Qwen on the first 21 prompts (`docs/results.md`). This runs the GPU setups on
the 129 prompts for the same five models as the CPU runs: Qwen2.5-0.5B,
SmolLM2-360M, Granite-4.0-350M, Pythia-410M and GPT-2 Medium. All of them
fit easily on a free 16 GB T4.

Setups per model (`SETUPS` in `scripts/gpu_run.py`): the reference HF fp32
on the GPU machine's CPU, then HF fp32, fp16, int8 and int4 on the GPU, and
llama.cpp Q8_0 on the GPU.

## 1. Start a GPU session

- **Colab:** Runtime > Change runtime type > T4 GPU.
- **Kaggle:** Settings > Accelerator > GPU T4, and turn Internet on.

## 2. One command does the rest

In a notebook cell (`!` runs a shell command):

```
!git clone -b <branch> https://github.com/Amkld52/DiffTest.git
!bash DiffTest/scripts/gpu_colab.sh
```

`<branch>` is the branch that holds this guide until it is merged, then
`main`. For one model only, add `--model-index N` (0 Qwen, 1 SmolLM2,
2 Granite, 3 Pythia, 4 GPT-2); `--runs N` sets the number of speed runs
(default 5).

`scripts/gpu_colab.sh` does, in order:

1. Reads the torch and llama-cpp-python versions from `requirements.txt`
   and installs the same torch version built for CUDA 12.8 (the pin is the
   CPU build).
2. Installs every other pin from `requirements.txt`, plus `bitsandbytes`
   (not pinned, because it needs a GPU; its version is recorded), then
   DiffTest itself without dependencies.
3. Compiles llama-cpp-python with CUDA at the pinned version (about 10-20
   minutes; a guess, not measured).
4. Prints the GPU name and whether llama.cpp can use the GPU (should be
   `True`).
5. Runs `python scripts/gpu_run.py` with any extra arguments.

`scripts/gpu_run.py` then, for each model, one process per step:

1. Downloads the model's Q8_0 GGUF at the exact commit in
   `docs/figures/model_files.json` and checks its size and SHA-256. A file
   already on disk that does not match is downloaded again; if it still
   does not match, the run stops.
2. `collect_runs.py --prompt-set extended` for every setup.
3. `correctness.py --prompt-set extended --check-tokens`.
4. `benchmark.py --runs N` (speed on this machine).
5. `pareto.py --prompt-set extended` and `sample_compare.py`.

It then checks that the HF weights it used are the commit the CPU runs used
(`docs/figures/results_summary.json`) and prints "the same" or "DIFFERS"
for each model.

## 3. Bring the results back

The script writes `results/gpu_summary.zip`. Download it (Colab: Files
panel, right-click, Download). Inside, everything is under `gpu/`:

- `gpu/<model folder>/`: `correctness-extended.json`, `benchmark.json`,
  `pareto-extended.md/.svg` and `sample_compare.md`, the same files in the
  same format as the CPU runs write in `results/<model folder>/`.
- `gpu/gpu_env.json`: Python, torch, bitsandbytes and llama-cpp-python
  versions, the GPU name, the HF version checks and the list of failed
  steps.
- `gpu/gpu_pip_freeze.txt`: every installed package version.

Because of the `gpu/` folder, unpacking the zip in `results/` never
overwrites the CPU results. The raw runs (about 90 MB per setup) stay on the
GPU machine and are not committed. Any doc number taken from these files
must be filled in by script, as for the CPU results.

The script exits with an error (code 1) and lists the failed steps if any
step failed; the other steps and models still run, and the zip holds what
finished.

## What was tested and what was not

Tested on a laptop without using its GPU, in `tests/test_gpu_run.py`. In CI,
the light test job runs the tests that need no torch, and the docker job
runs the rest, the dry run included, except the two that read `docs/`
(the image leaves `docs/` out):

- The script imports and its arguments work: defaults, `--model-index`,
  `--runs`, and errors for `--runs 0` and `--model-index 5`.
- Every one of the five model files has exactly one entry (exact commit,
  size and SHA-256) in `docs/figures/model_files.json`, and the five models
  are the ones in the CPU results.
- Every setup name exists in `benchmark.py`.
- The download logic, with the download replaced by a stand-in: a correct
  file on disk is kept without downloading; a wrong one is downloaded again
  at the pinned commit; one that still does not match stops the run.
- Without a GPU the real run refuses to start and points to `--dry-run`
  (tested by pretending no GPU is present).
- The zip puts everything under `gpu/` and leaves the raw runs out.
- The HF version check says "the same", "DIFFERS", or that there is no CPU
  run to compare with.
- `gpu_colab.sh` is valid bash, and the two pins it reads exist in
  `requirements.txt`.
- A **dry run** of the whole pipeline on CPU: `python scripts/gpu_run.py
  --dry-run` uses a tiny test model, two CPU setups (HF fp32 and ONNX
  Runtime fp32), the 21-prompt set and one speed run. It goes through
  collect, correctness, benchmark, Pareto, the version check and the zip,
  and exits 0 (about a minute).

Not tested (needs a GPU or a cloud session):

- Any GPU setup: HF fp32/fp16/int8/int4 on CUDA and llama.cpp on CUDA.
- The CUDA 12.8 torch install, the bitsandbytes install, and compiling
  llama-cpp-python with CUDA.
- Whether Colab's or Kaggle's Python version can install every pin in
  `requirements.txt` (the pins were made on Python 3.14).
- The downloads of the five real model files (only the logic was tested).
- The run on the real 129 prompts and five models, and how long it takes:
  no time estimate is measured.
- That the GPU check (`llama_supports_gpu_offload`) and the runner's refusal
  of `n_gpu_layers` on a CPU-only build behave the same on the cloud
  machine (the refusal itself is tested in `tests/test_runners_tiny.py`).

## What to look out for

- **Qwen's Q8_0 on the GPU is the official file**, which holds different
  weights from the HF model (`docs/gguf_provenance.md`). Its GPU llama.cpp
  result must be labelled "different weights" and kept out of Pareto fronts
  and recommendations, as on the CPU.
- **The reference is collected again** on the GPU machine (HF fp32 on its
  CPU), so every number comes from the same library versions. Expect it to
  match the laptop's reference closely, but not necessarily bit for bit.
- **int8 and int4** use bitsandbytes, whose kernels differ between GPU
  generations. A T4 result may not match the laptop GPU's 21-prompt numbers.
- **Speed** on a shared cloud GPU varies even more than on a laptop, and
  speeds are only comparable within one session. Use the range over the
  runs, not a single number, and never compare speeds across machines.
- **If only the reference finishes for a model**, `pareto.py` stops with an
  error (it has no other setup to place); the script reports that step as
  failed and goes on.
