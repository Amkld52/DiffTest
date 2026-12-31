# DiffTest

Run the same language model through different inference stacks and precisions,
measure where their outputs diverge, and find the fastest setup that stays
correct.

DiffTest only **detects and explains** differences. It does not fix the
engines it tests.

> **Status: early research code.** The runners, comparison scripts and
> benchmarks work. The metrics library, thresholds, layer bisection, prompt
> minimisation, reports and the `difftest` command are still being built.
> All results so far come from small samples (10-129 prompts, three small
> models from two families, one laptop).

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
leave out. The llama.cpp scripts expect a Q8 GGUF in `models/`, for example:

```bash
python -c "from huggingface_hub import hf_hub_download as d; \
d('Qwen/Qwen2.5-0.5B-Instruct-GGUF', 'qwen2.5-0.5b-instruct-q8_0.gguf', local_dir='models')"
```

Then, on any machine (CPU is enough):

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
[docs/gpu_run.md](docs/gpu_run.md) (untested). Add `--prompt-set extended`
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

Qwen2.5-0.5B-Instruct, compared with HF fp32 on CPU, 21 prompts:

| Configuration | Mean KL | Top-1 agreement | Token match (16 tokens) |
|---|---|---|---|
| HF fp16 (GPU) | 0.0000 | 1.00 | 1.00 |
| ONNX Runtime fp32 | 0.0000 | 1.00 | 1.00 |
| HF int8 (GPU) | 0.014 | 0.90 | 0.63 |
| llama.cpp Q8 | 0.033 | 0.90 | 0.58 |
| HF int4 (GPU) | 0.343 | 0.71 | 0.31 |

- Two fp32 stacks (HF on CPU or GPU, ONNX Runtime) agree to about 1e-5 at
  every layer; repeat runs are bit-identical. That is the noise floor.
- llama.cpp Q8's layer outputs differ by 4-14%, about 10,000 times the
  engine noise. On Qwen this gap is *not* explained by the 8-bit weights:
  llama.cpp's own 16-bit file of the same model is almost as far from fp32 as
  its Q8 file (generated table in `docs/q8_error_analysis.md`). The cause,
  shown by swapping weights: the official Qwen GGUF files hold *different
  weights* from the HF release (`docs/qwen_16bit_gap.md`). The other four
  models' GGUFs hold the HF weights.
- int4 changes the first generated token on roughly 3 prompts in 10.
- Speed changes a lot between runs on a laptop, so compare speeds only over
  repeated runs (`benchmark.py --runs 3`).

On 129 prompts (CPU setups, 95% confidence intervals) the llama.cpp Q8 and
ONNX conclusions hold, and the same holds for a second model family
(SmolLM2-360M), though Q8's KL there is about 9 times smaller:
[docs/sample_size.md](docs/sample_size.md),
[docs/second_model.md](docs/second_model.md). Noise-floor data:
[docs/noise_floor.md](docs/noise_floor.md).

Full numbers and method notes are in [NOTES.md](NOTES.md).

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
