# DiffTest

Run the same language model through different inference stacks and precisions,
measure where their outputs diverge, and find the fastest setup that stays
correct.

DiffTest only **detects and explains** differences. It does not fix the
engines it tests.

> **Status: early research code.** The runners, comparison scripts and
> benchmarks work. The metrics library, thresholds, layer bisection, prompt
> minimisation, reports and the `difftest` command are still being built.
> All results so far come from small samples (prompt sets of 21, 105 and
> 129 prompts, five small models from five families, one laptop, CPU; GPU
> numbers only for Qwen on 21 prompts).

## What it can do today

| Piece | Where | What it does |
|---|---|---|
| Runners | `difftest/runners/` | One interface for Hugging Face (fp32, fp16, bf16, int8, int4), llama.cpp (GGUF) and ONNX Runtime (fp32): greedy generation, next-token logits, per-layer activations |
| Comparisons | `scripts/compare*.py` | Token match, first difference, KL divergence and top-1 agreement between stacks, overall and per language category |
| Layer comparison | `scripts/compare_layers.py` | Cosine similarity and relative L2 of every layer's output, llama.cpp vs Hugging Face |
| Noise floor | `scripts/noise_check.py`, `scripts/noise_layers.py` | How far apart outputs and activations are when nothing is wrong (reruns, other hardware, other engine, half precision) |
| Benchmark | `scripts/benchmark.py` | Load time, latency, tokens per second and peak RAM/GPU memory per configuration, repeated runs with spread |
| Recommender | `scripts/correctness.py`, `scripts/recommend.py` | The fastest configuration that stays inside the correctness limits you give, with the reason |

## Quick start

Python 3.12 or newer: the pinned versions have no packages for older Pythons
(CI uses 3.12; also run on 3.14). In a fresh virtual environment, install the
pinned versions (CPU build of torch):

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
pip install -e . --no-deps
```

llama-cpp-python is compiled from source during the install, which needs a
C/C++ compiler (`build-essential` on Debian/Ubuntu).

int8/int4 need an NVIDIA GPU and `bitsandbytes`, which the CPU requirements
leave out.

### One model through two engines

SmolLM2-360M through Hugging Face (fp32, the reference) and llama.cpp (Q8_0),
on the 21 short prompts, on a CPU (about a minute, plus the downloads):

```bash
python scripts/get_gguf.py smollm2-360m-instruct-q8_0.gguf   # GGUF into models/, hash checked
difftest compare --model HuggingFaceTB/SmolLM2-360M-Instruct \
    --gguf models/smollm2-360m-instruct-q8_0.gguf --setups "hf fp32 cpu,llama.cpp q8 cpu"
```

The HF model is downloaded into the Hugging Face cache on first use. The
output lists every other setup as "skip ... no saved run" (only two were
run), then one table:

- **mean KL [95% CI]**: how different llama.cpp's next-token probabilities
  are from HF fp32's, averaged over the prompts (0 = identical), with a 95%
  bootstrap interval over prompts.
- **top-1**: share of prompts whose most likely next token is the same.
- **tok match**: share of the 16 generated tokens that are the same.
- One line per prompt category below it (3-4 prompts each, so wide intervals).

Everything is saved in `results/HuggingFaceTB--SmolLM2-360M-Instruct/`
(`correctness.json`, and the raw outputs in `runs/`). `--prompt-set extended`
uses 129 prompts. `python scripts/get_gguf.py --list` shows every GGUF file
DiffTest knows. The official Qwen GGUF files hold different weights from
Qwen's HF model ([docs/gguf_provenance.md](docs/gguf_provenance.md)), so a
llama.cpp-vs-HF comparison on them measures the weights as well as the
engine; SmolLM2's file holds the HF weights.

### The full pipeline

The scripts default to Qwen2.5-0.5B-Instruct and its official Q8_0 GGUF
(`python scripts/get_gguf.py qwen2.5-0.5b-instruct-q8_0.gguf`); pass
`--model` and `--gguf` for another model. On any machine (CPU is enough):

```bash
python scripts/compare_layers.py              # layer by layer, llama.cpp vs HF fp32
python scripts/collect_runs.py                # save every setup's outputs once
python scripts/correctness.py                 # closeness to HF fp32, from the saved runs
python scripts/benchmark.py --runs 3          # speed and memory
python scripts/recommend.py --max-mean-kl 0.05 --min-top1 0.9
```

Setups that need a GPU are skipped, with a message, when there is none.
`python scripts/compare_all.py` (HF int8 / int4 / llama.cpp vs HF fp16) needs
a CUDA GPU. For the GPU setups on a free cloud GPU, see
[docs/gpu_run.md](docs/gpu_run.md) (tested on CPU only; never run on a GPU). Add `--prompt-set extended`
to `collect_runs.py`, `correctness.py`, `pareto.py` and `recommend.py` for
the 129-prompt set.

The limits in the last line are examples only; DiffTest does not yet ship
calibrated thresholds. Scripts write to `results/` (git-ignored).

**A first run in a few minutes, on any CPU:**
[examples/tiny/](examples/tiny/README.md) walks through compare, bench and
recommend on a 5 MB test model and checks the output:

```bash
python examples/tiny/run_example.py
```

The same steps are available as one command, `difftest` (installed by
`pip install -e .`): `difftest compare`, `difftest bench`,
`difftest recommend`, `difftest reproduce`. See [docs/usage.md](docs/usage.md)
for every option, the config file and the Python API.

## Using a runner from Python

```python
from difftest.runners.llamacpp import LlamaCppRunner

r = LlamaCppRunner()
r.load("models/qwen2.5-0.5b-instruct-q8_0.gguf")
r.generate(["The capital of France is"], max_new_tokens=8)[0].text
r.get_logits("2 + 2 =")                 # next-token scores, 1-D float32
r.get_activations("2 + 2 =", layers=[0, 12, 24])
```

Every runner decodes greedily with no repetition penalty, stops at any of the
model's stop tokens and leaves the stop token out of `token_ids`, so
differences come from the engines, not from settings. Activations are numbered
the same way in every stack: key 0 is the embedding output and the last key is
after the final norm (see [docs/activations.md](docs/activations.md)). The
interface is described in [docs/interface.md](docs/interface.md).

## Selected findings (small samples)

Every table below is generated by `scripts/fill_docs.py` from the committed
result files in `docs/figures/`, with 95% bootstrap confidence intervals over
prompts. Full write-up: [docs/results.md](docs/results.md).

Five models on CPU, compared with HF fp32, extended prompt set:

<!-- table: main_results -->
| model | setup | mean KL [95% CI] | top-1 [95% CI] | token match |
|---|---|---|---|---|
| Qwen2.5-0.5B | llama.cpp Q8_0 (self-converted) | 0.00407 [0.00339, 0.00487] | 0.97 [0.94, 0.99] | 0.77 |
| Qwen2.5-0.5B | HF bf16 | 0.00177 [0.00142, 0.0022] | 0.98 [0.95, 1] | 0.82 |
| Qwen2.5-0.5B | ONNX Runtime fp32 | 2.35e-11 [1.62e-11, 3.39e-11] | 1 [1, 1] | 1 |
| SmolLM2-360M | llama.cpp Q8_0 | 0.00319 [0.00261, 0.00388] | 0.94 [0.89, 0.98] | 0.74 |
| SmolLM2-360M | HF bf16 | 0.000496 [0.000419, 0.000582] | 0.99 [0.98, 1] | 0.84 |
| SmolLM2-360M | ONNX Runtime fp32 | 4.27e-12 [3.6e-12, 4.99e-12] | 1 [1, 1] | 1 |
| Granite-4.0-350M | llama.cpp Q8_0 | 0.00554 [0.00398, 0.00779] | 0.96 [0.92, 0.99] | 0.76 |
| Granite-4.0-350M | HF bf16 | 0.000866 [0.000747, 0.001] | 0.99 [0.98, 1] | 0.88 |
| Granite-4.0-350M | ONNX Runtime fp32 | 7.27e-12 [6.25e-12, 8.44e-12] | 1 [1, 1] | 1 |
| Pythia-410M | llama.cpp Q8_0 | 0.00162 [0.00141, 0.00186] | 0.99 [0.98, 1] | 0.84 |
| Pythia-410M | HF bf16 | 0.0089 [0.00729, 0.0109] | 0.91 [0.86, 0.96] | 0.67 |
| Pythia-410M | ONNX Runtime fp32 | 1.49e-09 [1.23e-09, 1.79e-09] | 1 [1, 1] | 1 |
| GPT-2-Medium | llama.cpp Q8_0 | 0.0253 [0.0222, 0.0285] | 0.79 [0.72, 0.86] | 0.43 |
| GPT-2-Medium | ONNX Runtime fp32 | 3.28e-11 [2.63e-11, 4.04e-11] | 1 [1, 1] | 1 |
<!-- /table -->

Qwen2.5-0.5B-Instruct including the GPU setups (first 21 prompts only):

<!-- table: gpu_21 -->
| setup | mean KL [95% CI] | top-1 [95% CI] | token match |
|---|---|---|---|
| HF fp32 (GPU) | 1.73e-11 [9.67e-12, 2.63e-11] | 1 [1, 1] | 1 |
| HF fp16 (GPU) | 3.38e-05 [2.03e-05, 5.04e-05] | 1 [1, 1] | 1 |
| HF int8 (GPU) | 0.0144 [0.0099, 0.0194] | 0.9 [0.76, 1] | 0.63 |
| HF int4 (GPU) | 0.343 [0.234, 0.463] | 0.71 [0.52, 0.9] | 0.31 |
| llama.cpp Q8_0 (official GGUF, different weights) | 0.0332 [0.0183, 0.0538] | 0.9 [0.76, 1] | 0.58 |
| ONNX Runtime fp32 | 1.63e-11 [9.98e-12, 2.41e-11] | 1 [1, 1] | 1 |
<!-- /table -->

- Two fp32 stacks (HF, ONNX Runtime) agree to within rounding, and repeat
  runs are bit-identical. That is the noise floor
  ([docs/noise_floor.md](docs/noise_floor.md)).
- How far llama.cpp Q8_0 is from fp32 depends strongly on the model. On Qwen
  the gap is *not* explained by the 8-bit weights: the official Qwen GGUF
  files hold *different weights* from the HF release, shown by swapping
  weights ([docs/qwen_16bit_gap.md](docs/qwen_16bit_gap.md)). Files made here
  from the HF weights put Qwen's Q8_0 among the closer models; every file of
  the other four models holds the HF weights
  ([docs/gguf_provenance.md](docs/gguf_provenance.md)).
- int4 has the largest difference from fp32 of every setup measured, but it
  was run only on the GPU, for Qwen, on the first 21 prompts.
- Speed changes between runs and sessions on a laptop, so speeds are
  compared only over repeated runs (`benchmark.py --runs 5`,
  [docs/benchmarking.md](docs/benchmarking.md)).

## Tests

```bash
ruff check difftest scripts tests
pytest -q
```

The runner tests use tiny models (a few MB, downloaded once). CI runs a light
job (lint, unit tests) and a `runners` job that runs the real runners on those
tiny models with the pinned versions; in that job a missing library is an
error, not a skip. A CPU [Dockerfile](Dockerfile) pins every version; a
third CI job (`docker`) builds it and runs the light tests inside it:

```bash
docker build -t difftest .
docker run --rm difftest pytest -q --ignore=tests/test_runners_tiny.py
```

## Layout

```
difftest/runners/   inference stacks behind one interface (BaseRunner)
difftest/metrics/   reusable metrics (in progress)
scripts/            experiments, benchmark, recommender
tests/              unit tests and tiny-model runner tests
docs/               interface and activation notes
```

## Project documents

- [CHANGELOG.md](CHANGELOG.md): what has changed (nothing released yet).
- [CONTRIBUTING.md](CONTRIBUTING.md): setup, how to run each CI job locally,
  conventions.
- [docs/licence_note.md](docs/licence_note.md): there is **no licence yet**,
  so others may not reuse the code; the note lists the usual choices, for the
  team to decide.
- [docs/release_checklist.md](docs/release_checklist.md): what must happen
  before a first release.

## Team

- Engines, benchmarking, tests, CI, Docker: Person A
- Metrics, thresholds, layer bisection, prompt minimisation, reports, CLI:
  Person B
