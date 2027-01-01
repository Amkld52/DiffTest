# Using DiffTest: command line and Python API

## Install

Python 3.12 or newer (the pinned versions need it; `--config` also needs
Python 3.11+ for `tomllib`). In a fresh virtual environment:

```bash
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
pip install -e . --no-deps        # from a checkout; adds the `difftest` command
```

`pip install git+https://github.com/Amkld52/DiffTest@main --no-deps` also
works after installing `requirements.txt`. The scripts are installed with
the package (as `difftest_scripts`), so the command needs no checkout.
Results are always written to `results/<model>/` under the current folder.

GGUF files for the llama.cpp setups: `python scripts/get_gguf.py FILE` puts a
file from `docs/figures/model_files.json` into `models/` and checks its
SHA-256 (`--list` shows them). A first run with two engines is in the
README ("One model through two engines").

## Command line

```
difftest [--config FILE] COMMAND [options]
```

| command | what it does | runs |
|---|---|---|
| `difftest compare` | saves each setup's outputs (one process per setup), then scores every setup against the reference: mean KL, top-1, token match, 95% CIs, per category | `collect_runs.py`, `correctness.py` |
| `difftest bench` | load time, latency, tokens/s, peak memory, each setup in fresh processes | `benchmark.py` |
| `difftest recommend` | the fastest setup inside the correctness limits you give | `recommend.py` |
| `difftest reproduce` | regenerates the published tables and figures and checks them (git checkout only; `--fast` uses tiny models) | `reproduce.py` |

`difftest <command> --help` explains every option. The common ones:

| option | default | meaning |
|---|---|---|
| `--model` | `Qwen/Qwen2.5-0.5B-Instruct` | Hugging Face model id |
| `--gguf` | `models/qwen2.5-0.5b-instruct-q8_0.gguf` | matching GGUF file (only for llama.cpp setups) |
| `--setups` | `hf fp32 cpu,llama.cpp q8 cpu,onnxruntime fp32 cpu` | comma-separated, names as in `scripts/benchmark.py` |
| `--prompt-set` | `category` | `category` (21), `extended` (129) or `varied` (105, five new categories) |
| `--reference` | `hf fp32 cpu` | what `compare` scores against (added automatically) |
| `--runs` | 3 | `bench`: fresh processes per setup |
| `--max-mean-kl`, `--min-top1` | none (required) | `recommend`: the limits; there are deliberately no defaults |
| `--min-token-match` | none | `recommend`: optional third limit |

The CLI runs the existing scripts unchanged, so it gives the same results as
running them by hand.

**Errors are reported before anything heavy starts** (exit code 2). Examples:
- `GGUF file not found: ...` when a llama.cpp setup is chosen without the file.
- `no CUDA GPU here, so these setups cannot run: hf int4 cuda`.
- `unknown setup(s): ...`, followed by the list of known setups.
- `recommend needs --max-mean-kl and --min-top1`.
- `config file not found` and `config file ... is not valid TOML`.

### Config file

Options can live in a TOML file. Keys are option names, written with `_` or
`-`. Options typed on the command line win.

```toml
# difftest.toml
model = "HuggingFaceTB/SmolLM2-360M-Instruct"
gguf = "models/smollm2-360m-instruct-q8_0.gguf"
setups = "hf fp32 cpu,llama.cpp q8 cpu"
prompt_set = "extended"
max_mean_kl = 0.01
min_top1 = 0.9
```

```bash
difftest --config difftest.toml compare
difftest --config difftest.toml bench --runs 3
difftest --config difftest.toml recommend
```

A complete run on a tiny model is in [examples/tiny/](../examples/tiny/README.md).

## Python API

These are the parts meant to be used directly. Anything else can change
without notice.

### Runners: `difftest.runners`

All three follow `BaseRunner` (`difftest/runners/base.py`, described in
`docs/interface.md`). Greedy decoding, no repetition penalty, stop at any stop
token (not included in `token_ids`).

```python
from difftest.runners.hf import HFRunner                 # precision fp32/fp16/bf16 (+int8/int4 on GPU)
from difftest.runners.llamacpp import LlamaCppRunner     # GGUF files
from difftest.runners.onnxrt import OnnxRuntimeRunner    # fp32, CPU

r = HFRunner()
r.load("Qwen/Qwen2.5-0.5B-Instruct", precision="fp32", device="cpu")
out = r.generate(["The capital of France is"], max_new_tokens=8)[0]
out.text, out.token_ids             # GenerationResult(prompt, text, token_ids)
r.get_logits("2 + 2 =")             # 1-D float32: next-token scores
r.get_activations("2 + 2 =")        # {0: embeddings, i: layer i, last: after final norm}
```

| method | returns |
|---|---|
| `load(model_id, **options)` | nothing. HF: `precision`, `device`, `revision`. llama.cpp: `n_ctx`, `n_gpu_layers`. ONNX: `revision`, `export_dir` |
| `generate(prompts, max_new_tokens)` | one `GenerationResult` per prompt |
| `get_logits(prompt)` | next-token scores after the prompt (1-D NumPy array) |
| `get_activations(prompt, layers=None)` | hidden state of the last prompt token per layer (`docs/activations.md`) |

### Saved runs: `difftest.collect`

```python
from difftest.collect import collect, load_run, prompts_from

prompts = prompts_from([("english", "The capital of France is"), ("numbers", "2 + 2 =")])
run = collect(r, prompts, "results/my-run", model="Qwen/Qwen2.5-0.5B-Instruct",
              precision="fp32", max_new_tokens=16)
run = load_run("results/my-run")     # later, without loading a model
run.info["model_version"], run.records[0].logits, run.records[0].activations
```

`collect` records what produced the run: model version, precision,
decoding, library versions and machine. `hub_commit(model_id)` and
`file_sha256(path)` give exact model versions.

### Statistics and speed: `difftest.bench`

| function | does |
|---|---|
| `bootstrap_ci(values, level=0.95, resamples=10000, seed=0)` | percentile bootstrap interval for a mean |
| `measure_speed(runner, prompts, max_new_tokens=32, repeats=3)` | latency and tokens/s with warm-up and GPU sync |
| `peak_memory()` | peak RAM of the process, peak GPU memory (PyTorch) |
| `pareto_front(points, speed=..., error=..., tolerance=0.0)` | setups no other setup beats on both speed and error |

### Metrics

The metrics used in the published results are in `scripts/correctness.py`:
`kl(ref_logits, logits)` (KL(reference ‖ other)), `token_match(a, b)` and
`compare(ref_run, other_run)` (all scores with CIs and per category). The
project's metrics package, `difftest.metrics`, is being built separately
(pull request #2). Once it is merged, these functions are meant to move
there.
