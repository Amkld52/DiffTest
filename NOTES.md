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

## Task 4: Third stack, ONNX Runtime

**What changed**
- `difftest/runners/onnxrt.py` (new): `OnnxRuntimeRunner`, which follows the
  same interface as the other two runners.
  - `load(model_id)` takes a normal Hugging Face model, converts it to an ONNX
    file the first time (about 40 s for Qwen 0.5B, 1.9 GB in
    `models/onnx/`, which git ignores), then reuses that file.
  - `generate`, `get_logits` and **`get_activations`** all work. The exported
    graph returns every layer's output too, so this stack is ready for layer
    bisection. llama.cpp is not.
- `tests/test_runners_tiny.py`: every shared test now also runs on ONNX
  Runtime, plus three new tests. ONNX logits and activations match HF
  (within 1e-4), ONNX generation matches plain greedy HF, and asking for
  anything other than fp32 gives a clear error.
- `requirements.txt`: onnxruntime, onnx, onnxscript and their dependencies,
  pinned. They were checked to resolve with the existing pins on Python 3.12.

**Why ONNX Runtime and not vLLM**
- vLLM needs a Linux GPU with a lot of memory and pins its own torch version.
  ONNX Runtime runs on this laptop's CPU, in CI and in the Docker image.
- I did not use Hugging Face's `optimum-onnx` exporter: it only supports
  transformers older than 4.58, and we use 5.23. The runner exports the model
  itself with `torch.onnx.export` instead, about 20 lines.

**How it works, in plain words**
- ONNX is a standard file format for neural networks. ONNX Runtime is a
  separate engine that runs those files with its own maths code, so it is a
  genuinely different stack from PyTorch, even with the same weights.
- To keep the code simple there is no "KV cache": each new token re-runs the
  whole sequence. It is slower (about 16 s for 10 prompts x 16 tokens on CPU),
  but easy to follow, and fine for short tests.

**Measured result (Qwen2.5-0.5B-Instruct, 10 prompts, laptop CPU)**
ONNX Runtime fp32 vs HF fp32:
- mean KL 1.8e-11, max KL 7.0e-11
- top-1 agreement 10/10
- largest logit difference 9.4e-05
- identical 16-token outputs 10/10
- all 25 activation layers within 1.1e-04

So a straight ONNX export is essentially exact, much closer than fp16 vs bf16.
This is a useful "should be identical" control. Small sample, one model.

**Limits**
- fp32 and CPU only for now. fp16 or GPU would need `onnxruntime-gpu`, and int8
  could use ONNX Runtime's own quantiser. Both are possible next steps.
- With 7 GB RAM, the HF fp32 model and the ONNX model don't fit in memory at
  the same time (my first attempt was killed). The comparison above loaded one
  model at a time.

**Something important found on the way (not changed, needs a decision)**
`HFRunner.generate` is not plain greedy decoding. Hugging Face's
`generate()` also applies settings from the model's `generation_config.json`,
and Qwen's file sets `repetition_penalty: 1.1`, which still applies when
`do_sample=False`. On the 10 usual prompts (fp16), 6 of 10 outputs change
when the penalty is turned off. What this means for results so far:
- KL and top-1 numbers are **not** affected, because `get_logits` returns raw scores.
- Token-match and first-difference numbers for **HF vs llama.cpp are
  affected**: HF penalised repeats and llama.cpp did not, so part of that
  gap came from the settings, not from llama.cpp.
- HF int8/int4 vs fp16 are not affected (both sides used the penalty).
Suggested fix: pass `repetition_penalty=1.0` in `HFRunner.generate`, then rerun
the comparison scripts. Related: HFRunner keeps the stop token in
`token_ids` (so does ONNX), while LlamaCppRunner drops it. That's a small
mismatch worth fixing at the same time.

## Task 5: Layer activations from llama.cpp

**What changed**
- `LlamaCppRunner.get_activations`: opens a temporary llama.cpp context with
  an "eval callback" (a Python function llama.cpp calls for each tensor it
  computes) and copies out `embd`, `l_out-N` and `result_norm` for the last
  prompt token. Keys match HFRunner: 0 = embeddings, last = after final norm.
- `scripts/compare_layers.py`: per-layer cosine / relative L2, llama.cpp Q8
  vs HF fp32, on the 21 category prompts; all rows go to
  `results/layer_compare.csv`.
- `docs/activations.md`: numbering table and how it works.

**Results (21 prompts, one 0.5B model, CPU; no activation noise floor yet)**
- Layer 0 ~0.5% apart everywhere. Hindi drifts earliest (~11-12% by layers
  3-7, others ~6-8%). English ends furthest apart (cosine 0.988 after the
  final norm).

**Not verified**
- GPU: the installed llama-cpp-python is a CPU-only build.
- It calls `libggml-base.so` through ctypes; a llama-cpp-python upgrade
  could break it (the tiny-model tests would fail).

## Fix: plain greedy decoding and stop tokens in every runner

**What changed** (the issue noted at the end of Task 4)
- `HFRunner.generate` passes `repetition_penalty=1.0`, so Qwen's
  `generation_config.json` (penalty 1.1) no longer changes the output.
- No runner keeps the stop token in `token_ids` any more (HF and ONNX did,
  llama.cpp did not).
- `LlamaCppRunner` stops on every end-of-generation token
  (`llama_vocab_is_eog`), not only `token_eos()`. Qwen has two (151645 and
  151643); before, llama.cpp ignored 151643 while HF stopped on it.

**Effect, measured** (scripts rerun on commit 7c0a6af = before, eb9270e =
after; same GPU, same 10 or 21 prompts, 16 new tokens, reference HF fp16)

`compare_all.py` (10 prompts):

| setup | token match before -> after | avg first diff before -> after |
|---|---|---|
| hf int8 | 0.47 -> 0.57 | 7.3 -> 8.7 |
| hf int4 | 0.28 -> 0.32 | 2.8 -> 2.8 |
| llama.cpp q8 | 0.46 -> 0.57 | 5.3 -> 6.2 |

- KL and top-1 are exactly the same before and after (they use raw logits).
- Example: "The capital of France is", HF vs llama.cpp went from 3/16 to
  15/16 matching tokens. With the penalty, HF wrote "It was founded in 789
  AD..." instead of "It is the largest city..."; "is" was already in the
  prompt, and the penalty marks down tokens that have appeared before.
- `compare_by_category.py`: first-difference positions moved for every
  category (e.g. llama.cpp q8 code 8.0 -> 12.0); KL and top-1 identical.
- Correction to the note above (end of Task 4) and to what I said in chat:
  int8/int4 vs fp16 **were** affected too. Both sides used the penalty, but
  the penalty depends on the text each run has already written, so once two
  runs differ by one token, the penalty pushes them further apart.
- HF fp32 vs llama.cpp Q8, 21 prompts, 16 tokens, after the fix: 6/21
  outputs identical, first difference at token 7.5 on average (no
  "before" run for this one).
- Small sample (10-21 prompts, one 0.5B model, one laptop GPU).

## CI: runner tests on tiny models

The light CI job only installs numpy, so it skips the real runner tests. A
second job (`runners`) installs `requirements.txt` (CPU torch,
llama-cpp-python, onnxruntime) and runs `tests/test_runners_tiny.py`.
It is slower because llama.cpp is compiled from source; pip's cache helps.

## A second model: Qwen2.5-1.5B-Instruct

`scripts/compare_all.py` now takes `--model` and `--gguf` (defaults unchanged:
the 0.5B model). The 1.5B Q8 GGUF is `models/qwen2.5-1.5b-instruct-q8_0.gguf`
(downloaded from Qwen/Qwen2.5-1.5B-Instruct-GGUF; git-ignored).

Same 10 prompts, 16 new tokens, reference HF fp16, laptop GPU, after the
greedy-decoding fix:

| setup | 0.5B token match | 1.5B token match | 0.5B mean KL | 1.5B mean KL | 0.5B top-1 | 1.5B top-1 |
|---|---|---|---|---|---|---|
| hf int8 | 0.57 | 0.79 | 0.0154 | 0.0161 | 0.90 | 1.00 |
| hf int4 | 0.32 | 0.33 | 0.3700 | 0.2834 | 0.80 | 0.90 |
| llama.cpp q8 | 0.57 | 0.69 | 0.0448 | 0.0194 | 0.80 | 0.80 |

- On these prompts the 1.5B model's int8 and Q8 versions stay closer to fp16
  than the 0.5B ones do; int4 is still far off on both.
- Two models and 10 prompts: a hint that size matters, not a rule.
- `compare_layers.py` was not run on 1.5B: HF fp32 on CPU needs about 6 GB
  of RAM and this machine has about 5 GB free.

## Review fixes (ONNX cache, CI strictness)

**ONNX export cache** (`difftest/runners/onnxrt.py`)
- `load` turns the revision ("main", a tag or a commit) into the exact commit
  id (`self.model_sha`) and loads tokenizer, stop tokens and weights from that
  commit, so they can never come from different versions.
- The default cache folder is now
  `models/onnx/<model>--<sha12>--export<N>--torch<version>`. A new model
  commit, a change to the export code (bump `EXPORT_VERSION`) or a new torch
  gives a fresh export instead of silently reusing an old file.
- Each export writes `export_info.json` (model, full sha, export version,
  torch, onnxruntime).
- Old folders named `...--main` are no longer used; they can be deleted by hand.
- Limitation: model_id must be a Hub model (a local folder is not supported).

**CI cannot pass by skipping** (`tests/test_runners_tiny.py`, `ci.yml`)
- With `DIFFTEST_REQUIRE_RUNNERS=1` (set in the CI `runners` job) a missing
  torch / transformers / llama.cpp / onnxruntime is an import error, not a
  skip. Without it (light CI job, laptops without the libraries) the file is
  skipped as before. Checked both by simulating a missing onnxruntime.

**Not done**
- Docker image still not built: Docker is not installed on this machine.
- `compare_layers.py` now takes `--model/--gguf/--device/--out`, but the 1.5B
  run with `--device cuda` ran out of RAM while loading (HF loads fp32 on the
  CPU first, then moves it to the GPU) and took the session down. Not retried.

## Benchmark: speed and memory per configuration

`scripts/benchmark.py` runs each configuration in its own process (so memory
does not leak between them) and saves `results/benchmark.json`. Speed only:
it does not say whether a configuration is correct enough; that needs the
thresholds (Person B).

First run: Qwen2.5-0.5B, 5 prompts, 32 new tokens, median of 3, RTX 5050
Laptop + WSL2 CPU. ONNX row is the second run (export already cached).

| config | load s | latency ms | tok/s | RAM MB | GPU MB |
|---|---|---|---|---|---|
| hf fp32 cpu | 3.34 | 87.2 | 14.6 | 3624 | - |
| hf fp16 cuda | 3.38 | 20.0 | 51.9 | 2682 | 965 |
| hf int8 cuda | 4.89 | 133.4 | 9.6 | 1949 | 617 |
| hf int4 cuda | 3.88 | 36.4 | 32.6 | 1980 | 470 |
| llama.cpp q8 cpu | 0.4 | 124.5 | 50.9 | 1436 | - |
| onnxruntime fp32 cpu | 4.99 | 69.0 | 9.6 | 3079 | - |

- int8 (bitsandbytes) is the slowest GPU option here; it saves GPU memory,
  not time. int4 is faster than int8 but much less accurate (see above).
- llama.cpp on CPU generates about as fast as HF fp16 on the GPU, with the
  least RAM, but its single-pass latency is high. A likely cause (not
  measured): the runner loads with `logits_all=True`, so every call computes
  logits for every prompt position, not just the last one.
- ONNX generation is slow because the runner has no KV cache (it re-runs the
  whole sequence for every new token). That is a runner limitation, not ONNX
  Runtime's speed.
- One machine, one small model, 5 prompts: rough numbers only.

## Activation noise floor (data for Person B's thresholds)

`scripts/noise_layers.py` compares per-layer activations (last prompt token)
against HF fp32 CPU for setups that should be harmless; all rows go to
`results/noise_layers.csv`. The 21 category prompts now live in
`scripts/category_prompts.py` (compare_layers.py uses it too; its output is
byte-for-byte unchanged).

Qwen2.5-0.5B, 21 prompts, layers 1-24, relative L2 difference:

| comparison | worst prompt, any layer | typical (mean) |
|---|---|---|
| HF fp32 CPU, rerun | 0 (bit-identical) | 0 |
| HF fp32 GPU (other kernels) | 5.9e-6 | ~2e-6 |
| ONNX Runtime fp32 CPU (other engine) | 6.4e-6 | ~3e-6 |
| HF fp16 GPU | 5.8e-3 | ~2e-3 |
| HF bf16 GPU | 3.9e-2 | ~1.7e-2 |
| llama.cpp Q8 CPU (from compare_layers.py) | - | ~4e-2 to 1.4e-1 |

- Same precision, different engine or hardware: about 1e-5 at most. A
  bigger gap between two fp32 stacks would point to a real problem.
- Half precision moves activations by 0.2% (fp16) to 2% (bf16) on average;
  bf16 is about 10x fp16, as expected from its fewer mantissa bits.
- llama.cpp Q8's layer gap is several times bf16's and about 10^4 times the
  engine noise, so it comes from 8-bit weights, not from llama.cpp's maths.
  **[Corrected 2026-12-31: not supported. On Qwen, llama.cpp's 16-bit GGUF is
  almost as far from fp32 as Q8 (`docs/q8_error_analysis.md`), so the gap is
  not from the 8-bit weights. Cause (found 2026-12-31): the official Qwen GGUF
  holds different weights from the HF release, `docs/qwen_16bit_gap.md`.]**
- Layer 0 is exactly 0 for bf16: the checkpoint is stored in bf16, so the
  embedding lookup loses nothing.
- Which of these levels counts as "acceptable" is Person B's call; this is
  only the measured data. One model, 21 prompts, one machine.

## Recommender (shared with Person B): first version

- `scripts/correctness.py`: for every configuration in benchmark.py, mean/max
  KL, top-1 agreement and token match against HF fp32 CPU on the 21 category
  prompts -> `results/correctness.json`. Both scripts build runners through
  the same `make_runner()` in benchmark.py, so they measure the same setups.
- `scripts/recommend.py`: joins benchmark.json and correctness.json and names
  the fastest configuration inside the limits, with the reason, plus every
  failure and why. The limits are required arguments with no defaults:
  choosing them is Person B's noise-threshold work.

First correctness run (Qwen2.5-0.5B, vs HF fp32 CPU, 21 prompts, 16 tokens):

| config | mean KL | max KL | top-1 | token match |
|---|---|---|---|---|
| hf fp16 cuda | 0.0000 | 0.0001 | 1.00 | 1.00 |
| hf int8 cuda | 0.0144 | 0.0435 | 0.90 | 0.63 |
| hf int4 cuda | 0.3427 | 1.0183 | 0.71 | 0.31 |
| llama.cpp q8 cpu | 0.0332 | 0.2062 | 0.90 | 0.58 |
| onnxruntime fp32 cpu | 0.0000 | 0.0000 | 1.00 | 1.00 |

With example limits (mean KL <= 0.05, top-1 >= 0.9, made up for testing):
recommended hf fp16 cuda (51.9 tok/s); llama.cpp q8 cpu (50.9) is within 5%;
int4 fails both limits.

**Speed is noisy (important):** a second llama.cpp benchmark run gave 35.9
tok/s instead of 50.9. On this laptop, speed changes far more than 5% between
runs, so the "within 5%" tie note is too optimistic and one benchmark run
cannot separate fp16 GPU from Q8 CPU. Next step: repeat the benchmark several
times and report the spread, the same way correctness has a noise floor.

## Pipeline: collect once, then correctness, benchmark and best trade-offs

**What changed**
- `difftest/collect.py` (new): `collect()` runs one loaded runner over a
  prompt list and saves a run folder: `run.json` (stack, model, exact model
  version, precision, decoding settings, library versions, machine) plus one
  `pNNN.json` record per prompt with its logits (`.npy`) and activations
  (`.npz`). `load_run()` reads it back. Analyses no longer need to load a model.
- `scripts/collect_runs.py` (new): saves a run for every configuration in
  `benchmark.py` under `results/<model>/runs/<config>/`. The model version is
  the Hub commit (HF, ONNX) or the GGUF file's SHA-256.
- `scripts/correctness.py`: now reads saved runs instead of loading models,
  so it takes seconds. `--reference` picks the reference (default HF fp32 CPU).
- `difftest/bench.py` (new): `measure_speed()` (one warm-up, 3 timed
  repeats, GPU sync, median), `peak_memory()`, `pareto_front()`.
- `scripts/benchmark.py`: uses `difftest.bench`, writes
  `results/<model>/benchmark.json`, `--runs N` fresh processes per setup with
  the slowest-to-fastest range, `--only` takes a comma-separated list, and a
  `raw` list keeps every single run. Adds `hf fp32 cuda` (noise-floor setup).
- `scripts/pareto.py` (new): table (`pareto.md`) and chart (`pareto.svg`)
  of speed against mean KL. KL at or below the noise floor (largest mean KL of
  HF fp32 GPU and ONNX fp32) counts as equal, so rounding never picks a winner.
- `scripts/recommend.py`: the decision is now a function, `recommend()`,
  that returns its answer instead of printing (so it can be tested). It works
  per model folder and treats setups whose speed ranges overlap (over 2+
  runs) as tied; with one run it falls back to "within 5%".
- `scripts/bench_all.py` (new): collect, correctness, benchmark and pareto
  for every model whose GGUF is present, one process per step, then
  `results/bench.csv` with one row per benchmark run.
- `scripts/check_layers.py` (new): checks that llama.cpp layer *i* matches
  HF layer *i* better than *i-1* or *i+1*, i.e. that the layer numbering in
  `docs/activations.md` really lines up.
- Full description: `docs/benchmarking.md`.

**Bug fixed before committing**
- `bench_all.py` called `benchmark.py --only "a,b,c"` and read
  `benchmark.json["raw"]`, but `benchmark.py` took one label only and saved no
  per-run list, so `bench_all.py` would have stopped at its benchmark step.
  Fixed in `benchmark.py`; a test in `tests/test_pareto.py` covers it.

**Not verified**
- `bench_all.py` has not been run end to end; the steps were run one by one.

## Bigger sample: 129 prompts (CPU setups, Qwen2.5-0.5B)

**What changed**
- `scripts/extended_prompts.py` (new): 108 short prompts, 18 per category,
  none repeating the 21.
- `collect_runs.py`, `correctness.py`, `pareto.py`, `recommend.py`:
  `--prompt-set extended` (21 + 108 = 129 prompts, saved separately so the
  21-prompt results are kept).
- `correctness.py`: 95% bootstrap confidence intervals and a per-category
  breakdown (`difftest.bench.bootstrap_ci`). `pareto.py` shows the intervals.
- `scripts/sample_compare.py` (new): first 21 vs new 108 vs all 129.

**Results** (vs HF fp32 CPU, 16 tokens; full write-up in `docs/sample_size.md`)

| setup | 21 prompts: mean KL, top-1 | 129 prompts: mean KL [95% CI], top-1 [95% CI] |
|---|---|---|
| llama.cpp Q8 CPU | 0.0332, 0.90 | 0.0298 [0.0244, 0.0357], 0.90 [0.84, 0.95] |
| ONNX Runtime fp32 CPU | 0.0000, 1.00 | 2.3e-11, 1.00 |

- The main conclusions hold; the llama.cpp interval is about 3x narrower.
- Changed: English is not llama.cpp's worst category (one prompt, "Roses are
  red, violets are", carried the 4-prompt mean), and Hindi/Arabic/Chinese do
  have first-token changes (top-1 0.86-0.90, not 1.00).
- Lead, not a finding: code lowest KL (0.015), numbers highest (0.042),
  intervals do not overlap.
- The 21 old prompts gave bit-identical logits and tokens in the new runs.
- Limits: one model, one machine, CPU only; GPU setups (fp16, int8, int4)
  keep their 21-prompt numbers. Speeds in the Pareto table are the earlier
  `--runs 3` benchmark, not re-measured.

## Recommender: known-answer tests and two fixes

Tests in `tests/test_recommend.py` with answers known in advance (numbers
shaped like the real 0.5B results): a tight limit must exclude int4 even
though it is fastest; a loose limit must pick the fastest setup; zero
tolerance leaves only the reference; passed setups come fastest first.

Two bugs found and fixed in `recommend()` (`scripts/recommend.py`):
- **NaN passed every limit.** `nan > 0.05` and `nan < 0.9` are both False,
  so a setup with NaN KL (e.g. broken logits) was recommended. The checks now
  ask "is it inside the limit?" (`not kl <= limit`), which NaN fails.
- **Unchecked setups vanished.** A setup with a speed result but no
  correctness result was silently left out. It is now listed as failed with
  "no correctness result". With `--prompt-set extended` this shows the four
  GPU setups that were not re-run on 129 prompts.

`recommend.py` also takes `--prompt-set extended`. Example (made-up limits,
mean KL <= 0.05, top-1 >= 0.85, 129 prompts, CPU setups): llama.cpp Q8 CPU.

## Layer comparison on Qwen2.5-1.5B (CPU, bf16 reference)

**What changed**
- `compare_layers.py`: `--precision bf16` for the HF reference (1.5B fp32
  needs about 6 GB of RAM; bf16 peaked at 3.9 GB, 30 s).
- `check_layers.py`: `--model/--gguf/--precision` (was fixed to 0.5B fp32);
  loads one model at a time.
- `scripts/layer_summary.py` (new): per-category mean relative L2 over the
  hidden layers from several compare_layers CSVs, side by side.

**Results** (21 prompts; full write-up in `docs/layers_1.5b.md`)
- A bf16 reference is good enough here: on 0.5B, fp32 vs bf16 reference
  gives 0.077 vs 0.078 mean relative L2.
- 1.5B Q8 vs HF bf16: 0.075 per hidden layer (0.5B: 0.077). Most of it
  appears in layer 1. Hindi is again the furthest apart (0.100 on both
  models).
- `check_layers.py`: llama.cpp layer i is closest to HF layer i on both
  models (no off-by-one), 29 entries for 1.5B, 25 for 0.5B.
- Limits: one machine, CPU, 3-4 prompts per category, last token only.

## A second model family: SmolLM2-360M-Instruct (CPU, 129 prompts)

**What changed**
- Ran collect, correctness, benchmark (`--runs 3`) and pareto on
  `HuggingFaceTB/SmolLM2-360M-Instruct` (Llama architecture, Apache-2.0) and
  its official Q8 GGUF. No runner changes were needed: the HF and llama.cpp
  tokenizers agree on all 129 prompts. `bench_all.py` lists the model.
- Full write-up: `docs/second_model.md`.

**Results** (vs HF fp32 CPU)

| model | llama.cpp Q8 mean KL [95% CI] | top-1 [95% CI] | ONNX fp32 KL |
|---|---|---|---|
| Qwen2.5-0.5B | 0.0298 [0.0244, 0.0357] | 0.90 [0.84, 0.95] | 2.3e-11 |
| SmolLM2-360M | 0.0032 [0.0026, 0.0039] | 0.94 [0.89, 0.98] | 4.3e-12 |

- Holds on both: ONNX fp32 = HF fp32 up to rounding; Q8 changes the top
  token on some prompts; Q8 is the fastest CPU setup.
- Differs: Q8's KL is about 9x larger on Qwen (intervals far apart), so a
  KL limit cannot be moved between models unmeasured. The Qwen per-category
  pattern (code lowest, numbers highest) does not repeat on SmolLM2.
- Limits: two small models, one laptop, CPU only, no int8/int4. SmolLM2 is
  mostly English, so its non-English prompts are unusual input for it.

## Noise floor on 129 prompts, two models (data for the thresholds)

**What changed**
- `scripts/noise_stats.py` (new): against the saved HF fp32 CPU run, a
  fresh-process rerun, ONNX fp32 and HF bf16 (CPU). Per layer: relative L2
  and 1 - cosine; logits: KL and top-token change. Mean, 95th and 99th
  percentile and max over prompts, written to `results/<model>/noise_stats.csv`.
  Tables in `docs/figures/noise_stats.csv` (now 540 rows with Granite, 68 KB).
- Summary: `docs/noise_floor.md`. Data only, no thresholds.

**Results**
- Rerun: exactly 0 everywhere, both models.
- ONNX fp32: about 1e-6 to 1e-5 relative L2 per layer, KL about 1e-11, no
  top-token change.
- bf16: about 1-2% per layer (Qwen) and 0.4-1.4% (SmolLM2). KL mean 1.8e-3
  and 5.0e-4. The top token changed on 3 of 129 (Qwen) and 1 of 129 (SmolLM2).
- 99th percentiles are 2-8 times the means, and noise differs between
  models.
- Limits: CPU only, two small models, last token only.

## GPU run guide (untested)

- `docs/gpu_run.md` and `scripts/gpu_run.py`: how to run HF fp32 GPU, fp16,
  int8, int4 and GPU llama.cpp on the 129 prompts on a free Colab/Kaggle GPU,
  for both models, and bring back only the small summary files. **Written on a
  CPU-only machine and not run yet.**
- New setup `llama.cpp q8 cuda` in `benchmark.py` (`n_gpu_layers=-1`).
- `LlamaCppRunner.load` now refuses `n_gpu_layers` when the installed
  llama-cpp-python has no GPU support. Before, a CPU-only build ignored it
  without a word, so a "GPU" result would have come from the CPU. Tested
  in `test_runners_tiny.py`.
- Known gap: `bench_all.py` includes `llama.cpp q8 cuda` on any machine with
  a CUDA GPU and stops if that setup fails (e.g. CPU-only llama.cpp build);
  `gpu_run.py` skips failing setups instead.

## A third model family: Granite-4.0-350M (CPU, 129 prompts)

**What changed**
- Ran the same pipeline on `ibm-granite/granite-4.0-350m` (IBM, Apache-2.0,
  dense 28-layer transformer) and its official Q8 GGUF; tokens, vocabulary
  and activation layout match between HF and llama.cpp, no runner changes.
  `bench_all.py` lists it. Noise data (rerun, bf16) collected too.
- `scripts/results_figures.py` (new): recomputes every headline number from
  the saved runs (cross-checked against `correctness-extended.json`), writes
  `docs/figures/results_summary.json` and three SVG charts.
- Write-up: `docs/three_models.md`.

**Results** (llama.cpp Q8 vs HF fp32 CPU)

| model | mean KL [95% CI] | top-1 | Q8 KL / bf16 KL |
|---|---|---|---|
| Qwen2.5-0.5B | 0.0298 [0.0244, 0.0357] | 0.90 | 17 |
| SmolLM2-360M | 0.0032 [0.0026, 0.0039] | 0.94 | 6.4 |
| Granite-4.0-350M | 0.0055 [0.0040, 0.0078] | 0.96 | 6.4 |

- Q8's error is model-dependent: Qwen is the outlier (5-9x the others), and
  it is more sensitive to Q8 relative to bf16 than the other two.
  **[Corrected 2026-12-31: the second half does not follow. Most of Qwen's
  llama.cpp Q8 error is already in llama.cpp's 16-bit file
  (`docs/q8_error_analysis.md`), so it is not sensitivity to 8-bit rounding.]**
- Same on all three: ONNX fp32 = HF fp32 (~1e-11 KL); Q8 changes the top
  token on 4-10% of prompts; Q8 is the fastest CPU setup (3.6-4.9x HF fp32).
- No category is worst on every model.
- Limits: three small models, one laptop, CPU only, no int8/int4. Cannot say
  why Qwen differs (vocabulary size ranks the same way, but three points
  cannot separate causes).

## Results write-up for readers outside the team

- `docs/results.md`: what DiffTest measures, setups, models, the 129-prompt
  set, the main table for all three models (plus the 21-prompt GPU numbers
  for Qwen), per-category findings, the per-layer view, the noise floor,
  speed, the recommender in one paragraph, limitations and how to reproduce.
  Each table cites the file its numbers come from.
- Figures (`docs/figures/`, drawn by `scripts/results_figures.py`):
  `kl-by-setup.svg`, `q8-kl-by-category.svg`, `layer-gap.svg`. Checked by
  rendering them to PNG and looking (label overlaps fixed).
- `docs/figures/noise_stats.csv` now includes Granite (540 rows).
- Checked while writing: HF and llama.cpp give identical token ids for
  Qwen2.5-0.5B on all 129 prompts too (before, only the 21 were checked).

## CI: three jobs, and the "Illegal instruction" fix

- Jobs: `test` (Ruff + pytest, no torch), `runners` (real runners on tiny
  models, pinned versions) and `docker` (builds the Dockerfile, runs the light
  tests inside it).
- `runners` crashed now and then with "Illegal instruction". Cause: pip's
  cache, restored between runs, held a llama-cpp-python wheel compiled for
  one runner's CPU ("native"). On a runner with an older CPU it crashed. A
  first fix (GGML_NATIVE=OFF plus a new cache key) did not work, because
  setup-python falls back to the newest older cache and pip reuses the
  cached wheel whatever CMAKE_ARGS says. The working fix installs
  llama-cpp-python with `--no-cache-dir`, so it is compiled fresh with
  GGML_NATIVE=OFF every run (about 3 minutes slower). It was green on two
  runs in a row after that.
- `collect_runs.py` imports torch inside `main()`, so the light job (no torch)
  can import it through correctness.py, pareto.py and recommend.py.
- `recommend.py` failure reasons show 3 decimals: 116/129 = 0.899 used to
  print as "top-1 0.90 < 0.9".

## Families four and five: Pythia-410M (and GPT-2 Medium, see below)

- Pythia-410M (EleutherAI, GPT-NeoX, Apache-2.0) with a community Q8 GGUF
  (mradermacher): tokens match on all 129 prompts. Q8 mean KL 0.0016
  [0.0014, 0.0019], top-1 0.99 (1 of 129 changed): the closest of all models.
  bf16 is *further* from fp32 than Q8 here (KL 0.0089, 11 top-token changes),
  unlike the first three models. ONNX KL 1.5e-9. Write-up:
  `docs/more_models.md`.
- H2O Danube3-500M was dropped: its official HF tokenizer and official GGUF
  give different token ids on all 129 prompts (the GGUF adds a leading-space
  token), so the engines would not see the same input. Documented as a
  finding; a fair comparison needs llama.cpp to take HF's token ids (runner
  interface change, not done).
- `LlamaCppRunner.get_activations`: index 0 comes from `inpL` (embeddings +
  learned positions) when the model has it. Needed for GPT-2, whose index 0
  was 66% off; other models have no `inpL` and are unchanged.

## GPT-2 Medium, and a re-check of the llama.cpp runner change

- GPT-2 Medium (MIT, community Q8 GGUF) on the 129 prompts: Q8 mean KL
  0.0253 [0.0222, 0.0285], top-1 0.79, the most top-token changes of all five
  models (27 of 129). ONNX KL 3.3e-11. `docs/more_models.md`.
- No bf16 noise data for GPT-2: bf16 generation on this CPU took 20-40 s
  per prompt (fp32: 1-5 s), so the 129 prompts would exceed the 15-minute job
  limit. `noise_stats.py` gained `--comparisons` to leave it out.
- The `inpL` change in the llama.cpp runner was re-checked on Qwen2.5-0.5B
  and 1.5B: `compare_layers.py` CSVs are byte-identical to those saved before
  the change, and `check_layers.py` prints the same as before.
  `docs/llamacpp_position_embeddings.md` explains the fix and the checks.

## Five models, varied prompts, deeper analysis (results.md rewritten)

- `scripts/varied_prompts.py`: 105 prompts in five new categories (long,
  instruction, JSON, reasoning, translation), prompt set `varied`. HF fp32 and
  llama.cpp Q8 ran on them for all five models (ONNX left out: it has no KV
  cache, so long prompts are slow, and it matched HF to <=1.5e-9 everywhere).
  Model ranking is the same as on the 129 prompts; long prompts are not
  harder; translation/reasoning tend to be highest.
- `scripts/deep_analysis.py` -> `docs/figures/analysis.json` and
  `margin-vs-change.svg`: paired model comparisons (Qwen and GPT-2 tied,
  all other pairs differ), where generated text first diverges, the
  reference's top-1/top-2 margin predicts top-token changes (AUC 0.85-0.95)
  while layer deviation does not, which prompts diverge most, and Q8 vs the
  noise floor (all Q8 differences are above engine noise).
- `scripts/sample_size.py` -> `docs/figures/sample_size.json` and
  `sample-size.svg`: 10 prompts rank clearly different models; 40-100
  prompts pin the mean to +-25%; Granite never does (one outlier prompt).
- `results_figures.py` covers five models and draws the varied-set chart;
  the category chart is now one colour with model names (five colours would
  not stay distinguishable). Palette slots 4-5 added in `pareto.py`.
- `docs/results.md` rewritten for five models with all of the above.

## One-command reproduction

- `scripts/reproduce.py` rebuilds `results_summary.json`, `analysis.json`,
  `sample_size.json` and the seven figures from the saved runs in a temporary
  folder and compares them with `docs/figures/` (numbers to 1e-9 relative,
  SVGs byte for byte). `--write` updates `docs/figures/`. `--fast` runs the
  tiny test models (HF fp32 rerun, bf16, ONNX, llama.cpp rerun) and compares
  with `tests/data/reproduce_fast.json`. Doc: `docs/reproduce.md`.
- `results_figures.py`, `deep_analysis.py` and `sample_size.py` take an output
  folder (`main(out)`), default `docs/figures`.
- Checked: full mode reports "everything matches" right after generation.

## The `difftest` command and docs/usage.md

- `difftest/cli.py`: `difftest compare | bench | recommend | reproduce`, a thin
  wrapper that runs the existing scripts in fresh processes with the same
  options (their behaviour is unchanged). `--config file.toml` supplies
  defaults; command-line options win. Problems the user can fix are reported
  before anything heavy starts, with exit code 2: missing GGUF, missing GPU
  for a cuda setup, unknown setup, missing limits, bad config file.
- `pyproject.toml`: entry point `difftest`, and `scripts/` is shipped as the
  package `difftest_scripts` (empty `scripts/__init__.py`), so the command
  works after a plain pip install. Packages are now listed explicitly: add
  `difftest.metrics` there when PR #2 merges.
- `docs/usage.md`: CLI options, config file and the public Python API
  (runners, `difftest.collect`, `difftest.bench`). `tests/test_cli.py`: 11 tests.

## Worked example on the tiny model

- `examples/tiny/`: `run_example.py` runs `difftest compare` (HF fp32 vs ONNX
  fp32, 21 prompts), `difftest bench` and `difftest recommend` with strict and
  loose limits on the 5 MB test model, then checks the scores against
  `expected/correctness.json` (top-1 and token match equal, KL within 1e-6).
  `README.md` explains how to read each output; `expected/*.txt` are sample
  console output. 1-3 minutes on a laptop CPU. `tests/test_example.py` runs it.
- `recommend.py` failure reasons show KL with 3 significant figures: a KL of
  4e-17 against a limit of 0 used to print as "0.0000 > 0.0".
- Tiny-model KLs can be about -1e-17: float rounding when two distributions
  agree to ~16 digits. Left as computed (not clamped), so committed numbers
  stay comparable.

## Clean-install checks

- Fresh Python 3.12.16 venv outside the repo (Python from uv; this machine
  only has 3.14): pinned `requirements.txt` installed in 2 min 51 s
  (llama-cpp-python compiled, GGML_NATIVE=OFF), then
  `pip install git+file://<repo>@claude/work --no-deps`. `difftest` was on the
  PATH and the scripts were installed as `difftest_scripts`. The tiny example,
  run from a separate folder against the installed package, finished with
  "scores match"; the light tests passed (93) in that venv.
- CI `docker` job: the image now also copies `examples/`, and a new step runs
  the example inside it. CI run 52659466928 (0759990) had failed because
  `tests/test_example.py` could not find `examples/` in the image.

## How many prompts are enough

- `docs/prompt_count.md` (from `docs/figures/sample_size.json`): 10-30
  prompts rank models whose Q8 errors differ clearly; 10 settle Q8-vs-bf16
  on each model; 40-100 pin the mean to about +-25%; Granite never does,
  because one prompt (KL 0.119, ~21x its mean) dominates. Subsets agreeing
  with the full sample does not prove the true order (Qwen vs GPT-2).

## Runner robustness on awkward inputs

- `docs/runner_edge_cases.md`, tests in `tests/test_runners_tiny.py`. Fixed:
  empty prompts now raise the same clear `ValueError` in all three runners
  (before: HF/ONNX crashed inside the model, llama.cpp silently returned
  meaningless scores); llama.cpp prompts longer than `n_ctx` give a clear
  error in `generate`/`get_logits` (before: a numpy broadcast error).
  Unicode, whitespace runs, one-token prompts and an immediate stop token
  already worked. No saved result is affected.

## Recommender evaluation and stress tests

- `scripts/recommend_eval.py` -> `docs/figures/recommender_eval.json`: on all
  five models and six example limit pairs, every pick (30/30) matches an
  independent pick from the raw numbers. Leave-one-model-out: limits from the
  other models' median accept Q8 for SmolLM2, Granite and Pythia but not for
  Qwen and GPT-2.
- Not re-run after the later recommender changes (ties, official Qwen files
  left out); a record of the older code. Current: recommender_eval_clean.json.
- Fixed in `recommend()`: KeyError with mixed single-run/multi-run speed rows;
  duplicate rows silently overwritten (now refused); NaN limits (now refused).
  `docs/recommender_eval.md`.

## KL is clamped at 0 (fixes the intermittent docker CI failure)

- Cause: on some CI runners the tiny model's ONNX-vs-HF KLs came out at about
  -1e-16 (float64 rounding when two distributions agree to ~16 digits), the
  mean KL was below 0, and ONNX passed the example's "KL <= 0" step and was
  recommended over the reference. KL cannot be negative, so a negative value
  could make a setup look more correct than the reference.
- Fix (`scripts/correctness.py`): `check_kl` returns 0 for values in
  (-1e-9, 0) and raises a clear error at -1e-9 or below (not rounding).
  Tests reproduce the bug first: a fixed pair of float32 logits one step
  apart gave -1.25e-16 before the fix.
- Published numbers: none changed. All 3,102 per-prompt KLs in the saved
  real-model runs were already >= 0 (checked with the unclamped formula), and
  `reproduce.py` matched every committed number. Changed only for the tiny
  test model: `examples/tiny/expected/` (ONNX mean KL 4.15e-17 -> 2.52e-16,
  per-category values and CI ends at the 1e-16 level; top-1 and token match
  unchanged) and `tests/data/reproduce_fast.json` (ONNX mean KL 4.878e-16 ->
  4.951e-16).
- `examples/tiny/run_example.py`: the strict step now also accepts ONNX when
  its clamped mean KL is exactly 0 (then it really is inside "KL <= 0", and
  it is faster). Before, it assumed only the reference could pass.
- An earlier note above ("Tiny-model KLs can be about -1e-17 ... left as
  computed") is superseded by this.

## Threads and batching; bench_all.py end to end

- `scripts/thread_noise.py` -> `results/<model>/thread_noise.json`,
  write-up `docs/thread_noise.md`. On Qwen2.5-0.5B and SmolLM2-360M, llama.cpp
  and ONNX Runtime are bit-identical at 1, 4, 8 and 20 threads (checked that
  the thread setting took effect: CPU/wall 1.0 at 1 thread, ~19.5 at 20). HF
  (PyTorch) is not: thread count or batch size changes logits by up to ~1e-4
  (mean KL 2e-12 to 1.5e-11), about the size of the HF-vs-ONNX engine noise,
  with no token changes. The script now exits with an error if an engine
  fails (it used to print the error and exit 0).
- `bench_all.py`, first full run, from a clean folder holding only SmolLM2's
  GGUF (`--runs 3`, CPU): exit 0 in 888 s, peak RAM 3.9 GB. It skipped the
  other models (GGUF not there) and wrote collect runs (21 prompts),
  correctness, benchmark, pareto and `results/bench.csv` (9 rows). Its Q8
  correctness (mean KL 4.09e-3 [1.58e-3, 7.35e-3], top-1 0.95) equals the
  saved first-21 numbers for SmolLM2 (`docs/figures/sample-compare-smollm2-360m.md`).
  Speeds were lower than in `docs/results.md` because large downloads ran at
  the same time; not comparable. Close to the 15-minute limit for one model:
  for several models, run the steps per model.
- README links CHANGELOG.md, CONTRIBUTING.md, the licence note and the release
  checklist.

## Token check for every GGUF; one SmolLM2 prompt left out

- `scripts/check_gguf_tokens.py` compares each GGUF's token ids with the HF
  tokenizer on all 234 prompts (129 + 105 varied); exit 1 on any difference.
  Qwen, Granite, Pythia and GPT-2: every file (Q8 and the new variants) matches
  on all 234. SmolLM2: every GGUF (the official Q8 and bartowski's variants)
  differs on one varied prompt, p041 ("Give two reasons why people keep plants
  at home.\n\n1."): the GGUF uses one "\n\n" token (1116) where HF uses two
  "\n" (198, 198). The 129-prompt set matches.
- The varied-set comparison had not been token-checked before (only the 129
  were). `results_figures.py` now leaves p041 out for SmolLM2
  (`TOKEN_MISMATCHES`, recorded as `excluded_prompts` in results_summary.json).
  Published numbers changed (reproduce.py listed them): SmolLM2 varied mean KL
  0.0054 [0.0038, 0.0076] -> 0.0052 [0.0036, 0.0073], top-1 0.943 -> 0.952,
  instruction category 0.0069 [0.0046, 0.0096] -> 0.0059 [0.0042, 0.0078]
  (n 21 -> 20), and the varied-set figure. No conclusion changes.
- A download job earlier reported success while `timeout` had killed it
  half way (the exit code came from the last command in the pipeline). The
  missing files were downloaded again with the Python exit code checked.

## GGUF variants: Qwen2.5-0.5B

- Collected llama.cpp F16, Q6_K, Q5_K_M, Q4_K_M (official Qwen GGUFs) on the
  129 prompts. vs HF fp32 (`results/Qwen--Qwen2.5-0.5B-Instruct/correctness-extended.json`):
  F16 0.0264 [0.0217, 0.0317], Q8_0 0.0298 [0.0244, 0.0357], Q6_K 0.0300
  [0.0246, 0.0365], Q5_K_M 0.0612 [0.0508, 0.0726], Q4_K_M 0.0969
  [0.0720, 0.1336] mean KL.
- **llama.cpp at F16 is almost as far from fp32 as Q8.** Most of Qwen's
  llama.cpp gap is therefore not from 8-bit weights; it is already there in
  llama.cpp's 16-bit path. This corrects the earlier reading (Task 5 /
  noise-floor notes) that the gap "comes from 8-bit weights, not llama.cpp's
  maths". The reason is not measured here (see the Q8 error analysis).
- Speeds: all seven CPU setups re-measured in one session, 2 runs each
  (`benchmark-variants.json`; 3 runs went over the 15-minute limit). Pareto:
  `docs/figures/pareto-qwen2.5-0.5b-variants.md/.svg`.
- Bug fixed: `pareto.py --bench-file` also renamed the correctness file it
  read; now only the outputs get the extra tag (test added).

## GGUF variants: Granite-4.0-350M

- Official IBM GGUFs (BF16, not F16; Q6_K, Q5_K_M, Q4_K_M), 129 prompts, vs HF
  fp32 (`results/ibm-granite--granite-4.0-350m/correctness-extended.json`):
  BF16 8.2e-5 [6.6e-5, 1.0e-4], Q8_0 0.0055 [0.0040, 0.0078], Q6_K 0.0293
  [0.0243, 0.0350], Q5_K_M 0.0654 [0.0521, 0.0811], Q4_K_M 0.186
  [0.150, 0.229] mean KL.
- Unlike Qwen, llama.cpp's 16-bit file is very close to fp32 here, so
  Granite's Q8 gap is quantisation. Q6_K is about 5x Q8_0.
- Speed (`benchmark-variants.json`, 2 runs): Q4_K_M only 17.5 tok/s with
  1.2 s latency (both runs), far slower than Q5_K_M (69.5). Not explained;
  reported as measured.

## GGUF variants: Pythia-410M

- mradermacher GGUFs (F16, Q6_K, Q5_K_M, Q4_K_M), 129 prompts, vs HF fp32
  (`results/EleutherAI--pythia-410m/correctness-extended.json`): F16 1e-4
  [1e-4, 1e-4], Q8_0 0.0016 [0.0014, 0.0019], Q6_K 0.0112 [0.0095, 0.0134],
  Q5_K_M 0.0186 [0.0156, 0.0220], Q4_K_M 0.0549 [0.0441, 0.0676] mean KL.
- As on Granite, the 16-bit file is near fp32, so Q8's gap is quantisation.
  Speeds (2 runs): Q6_K 37.2, Q5_K_M 36.0, Q8 31.6, Q4_K_M 31.8, F16 23.9,
  HF fp32 12.8 tok/s.

## GGUF variants: GPT-2 Medium, and what the files really contain

- mradermacher GGUFs, 129 prompts, vs HF fp32
  (`results/openai-community--gpt2-medium/correctness-extended.json`): F16
  1.15e-5 [1.03e-5, 1.26e-5], Q8_0 0.0253 [0.0222, 0.0285], Q6_K 0.259 [0.228, 0.292], Q5_K_M 0.261
  [0.230, 0.294], Q4_K_M 0.263 [0.230, 0.298] mean KL. Q6_K, Q5_K_M and Q4_K_M
  are about equal and 10x Q8_0: the error does not fall with more bits.
- `scripts/gguf_tensor_types.py` -> `docs/figures/gguf_tensor_types.json` (needs
  `pip install gguf`): the tensor types inside every file used. A file's name
  does not say what it holds:
  - Qwen "Q6_K" is mostly Q8_0 (146 of 170 weight tensors), which is why its KL
    equals Q8_0's. Qwen "Q5_K_M"/"Q4_K_M" are mostly legacy Q5_1/Q5_0 (133),
    with 12 K-quant tensors.
  - GPT-2: the output head is Q6_K in all of Q6_K, Q5_K_M and Q4_K_M. That fits
    the plateau if the head dominates, but Pythia has the same layout and its
    KL keeps growing (0.011, 0.019, 0.055). Hypothesis only, not tested.

## Recommender on the extended setups

- `recommend_eval.py --bench-file benchmark-variants.json` ->
  `docs/figures/recommender_eval_variants.json`: four models (SmolLM2 has no
  variant runs), seven CPU setups each, six example limit pairs. Every pick
  agrees with the answer worked out from the raw numbers. With 16-bit GGUFs
  available, tight limits often pick llama.cpp F16/BF16 (faster than HF fp32,
  near-exact on Granite, Pythia and GPT-2); with no limit the fastest file wins
  (Q5_K_M on Qwen and Granite, Q6_K on Pythia, Q4_K_M on GPT-2).
  `docs/figures/recommender_eval.json` (original three setups) is unchanged.
- Not re-run after the later recommender changes (ties, official Qwen files
  left out); a record of the older code. Current: recommender_eval_clean.json.

## Q8 error analysis (exploratory) and generated doc tables

- `scripts/q8_error_analysis.py` simulates llama.cpp's Q8_0 on each model's HF
  weights (blocks of 32, scale = max|x|/127 stored as fp16) and records
  reconstruction error, block max/mean, weight kurtosis and activation
  outlier statistics next to llama.cpp's measured 16-bit and Q8_0 KL ->
  `docs/figures/q8_error_analysis.json`, `q8-error-analysis.svg`,
  `docs/q8_error_analysis.md`. Descriptive only (five models).
- Supported/weakened (see the doc): Q8_0 rounding error is nearly the same on
  every model (weakens "harder to round"); Qwen's KL is mostly already in its
  16-bit file (so not from 8-bit rounding); weight kurtosis orders the models
  like their KL (consistent, not shown); activation outliers point the other
  way (weakened).
- `scripts/fill_docs.py`: tables in docs are filled from committed result
  files between `<!-- table: NAME -->` markers; `--check` fails if a doc is
  out of date. Choice (conservative): tables read only committed files in
  docs/figures/, so they regenerate from a fresh clone.
- Memory: the simulation runs in float32 and samples 2M values for kurtosis on
  the largest tensors (Qwen's embedding has 136M values); peak 2.7 GB.

## Python 3.13 and fresh-clone checks

- Python 3.13.18 (from uv), fresh venv outside the repo: pinned
  `requirements.txt` installed in 2 min 56 s (llama-cpp-python compiled), then
  `pip install git+file://<repo>@work/pending --no-deps`. The tiny example ran
  ("scores match") and all 162 tests passed, including the tiny-model runner
  tests.
- Fresh clone of work/pending with `results/` linked to the saved runs:
  `scripts/reproduce.py` reported "everything matches" and
  `scripts/fill_docs.py --check` "up to date".

## Correction: Qwen's llama.cpp gap is not from 8-bit weights

Searched README, NOTES, docs/, CLAUDE.md and PROGRESS_LOCAL.md for claims that
llama.cpp Q8's error on Qwen comes from the 8-bit weights. Changed (5 places):
1. README.md, "Selected findings": the llama.cpp layer-gap bullet.
2. NOTES.md, "Activation noise floor": marked [Corrected], wording kept.
3. NOTES.md, "A third model family": the "more sensitive to Q8" line, marked
   [Corrected].
4. docs/three_models.md, "What it supports": the bullet "Qwen is more
   sensitive to Q8 than to bf16" rewritten.
5. docs/results.md, "What this shows": the bf16-vs-Q8 bullet now says it
   compares two engines and that Qwen's gap is not about bit width.
CLAUDE.md and PROGRESS_LOCAL.md had no such claim. What the data supports:
on Qwen, llama.cpp's 16-bit GGUF is almost as far from HF fp32 as its Q8_0,
so the gap is not from the 8-bit weights; its cause is open.

## Qwen's 16-bit gap: the official GGUF holds different weights

- `scripts/qwen_16bit_gap.py` -> `docs/figures/qwen_16bit_gap.json`, write-up
  `docs/qwen_16bit_gap.md` (tables generated). Ruled out one at a time:
  tokens, tied embeddings, logit/softmax precision, RoPE/context settings,
  vocabulary/logit bias, KV cache precision (f32 cache gives the same KL),
  float16 matmul inputs (simulated in HF: far too small). The gap is there at
  the first token and starts in transformer layer 1.
- Demonstrated cause: most tensors of the official Qwen GGUF differ from the
  HF safetensors (all attention, MLP and norm weights; biases, embeddings and
  final norm identical). HF fp32 running the GGUF's weights matches llama.cpp
  F16 about as closely as the other models' 16-bit files match HF, and is as
  far from the original HF as llama.cpp is. The HF weight file is the same at
  every HF commit, so the GGUF was not made from an older HF upload.
- `scripts/check_gguf_weights.py` -> `docs/figures/gguf_weight_check.json`:
  norm weights (stored F32) of every GGUF vs HF. All five official Qwen files
  differ; every file of the other four models matches. Exit 1 while any file
  differs.
- Consequence: every Qwen llama.cpp number compares different weights, not
  only engines. Updated the pointers added in the previous correction (README,
  docs/results.md, docs/three_models.md, docs/q8_error_analysis.md, NOTES) from
  "cause open" to this cause. Still open: why the GGUF differs, and a fair Qwen
  engine comparison (needs a GGUF converted from the HF safetensors; the
  converter was not available here).
- Choice (conservative): published Qwen numbers are left as measured, with
  this caveat, rather than removed.

## Tokenizer compatibility check

- `difftest/tokcheck.py` (optional, additive; no runner changes): `compare()`
  lists every prompt whose token ids differ between two tokenizers, with both
  id lists and the first differing position; `hf_tokenizer()` and
  `gguf_tokenizer()` call the tokenizers exactly as the runners do.
- `scripts/correctness.py --check-tokens`: before any metric, checks every
  saved llama.cpp and ONNX setup and stores mismatches under
  `token_mismatches`. Choice (conservative): it reports and excludes nothing.
- `scripts/check_tokens_all.py` -> `docs/figures/token_check.json`: every GGUF
  and the ONNX runner's tokenizer for all five models, plus Danube3, on 234
  prompts. Mismatches: Danube3 on every prompt (from the first token);
  SmolLM2's five GGUFs on the one varied prompt with "\n\n". Everything else
  matches. Write-up with generated tables: `docs/token_compatibility.md`.

## Model file integrity

- `difftest/integrity.py`: `verify()` (size then SHA-256; truncated, corrupt
  and missing files raise `IntegrityError`), `expected_file()` (commit, size,
  SHA-256 from the Hub's LFS metadata), `download()` (resumes via
  huggingface_hub, then verifies; fails loudly).
- `scripts/verify_models.py [--fetch]` and the manifest
  `docs/figures/model_files.json` (27 GGUFs): all GGUFs and the HF safetensors
  of seven models verified on this machine.
- `collect_runs.py` refuses a GGUF whose hash does not match its manifest
  entry. Choice (conservative): an unlisted GGUF is used with a warning, since
  it cannot be checked. Doc: `docs/file_integrity.md`; tests for truncated,
  corrupt and missing files and a downloader that returns half a file.

## Statistical rigour: five speed runs, intervals, what the prompts can detect

- Speed re-run with `benchmark.py --runs 5` for every CPU setup of all five
  models (seven setups each; SmolLM2 three, since its other GGUFs are not
  run), one setup per command so each stays under 15 minutes. New option
  `--merge` collects them in `results/<model>/benchmark-runs5.json` (refuses
  a file with other prompts, token counts or run counts). Every setup got the
  full five runs; none was reduced. Summary: `scripts/summarise_speed.py` ->
  `docs/figures/speed_runs5.json` (median, IQR, slowest-fastest, peak RAM);
  generated table in `docs/benchmarking.md`.
- The llama.cpp speeds of this session are lower than the earlier three-run
  tables (same machine, different session). Choice (conservative): the older
  docs keep their numbers as a record of their session; the five-run table is
  the current one, and docs say to compare speeds within one table only.
- `scripts/detectable.py` -> `docs/figures/detectable.json`: for every setup
  the 95% bootstrap interval half-width of mean KL and top-1, and paired
  intervals between neighbouring llama.cpp file types. Written up with
  generated tables in `docs/sample_size.md` ("What 129 prompts can and cannot
  detect"). Two neighbouring pairs on GPT-2 and one on Qwen cannot be
  separated with these prompts.
- `scripts/snapshot_results.py` -> `docs/figures/results_snapshot.json`: the
  correctness numbers with intervals for every setup (from
  `correctness-extended.json`), the 21-prompt GPU numbers and the thread
  noise, so the doc tables can be regenerated from a fresh clone.
- README "Selected findings" now shows generated tables with intervals
  instead of hand-typed numbers.

## Consolidated write-up and one regenerate command

- `docs/results.md` rewritten: every table is a generated block
  (`fill_docs.py`, from `docs/figures/`), the prose carries no numbers of its
  own, and a Limitations section lists Danube3, SmolLM2 prompt p041, the open
  Qwen weights question, the reduced coverage (no GPT-2 bf16, GPU only on 21
  Qwen prompts, untested GPU guide) and the one CPU machine. The five-run
  speed benchmark is complete, so no reduced speed run is listed.
- `docs/report_outline.md` created (it was requested earlier but had not
  been written): structure only, every number to be copied from a named
  generated table.
- `python scripts/reproduce.py --write` is the single command: it rebuilds
  every summary file and figure and then every generated doc table. Check
  mode also fails if any doc table is out of date. `snapshot_results.py`,
  `summarise_speed.py` and `detectable.py` take an output folder for this.
- New generated table `prompt_sets` (counts from the prompt lists).
- Changed presentation, same data: numbers in generated tables show three
  significant figures, so for example the 21-prompt HF fp16 GPU mean KL now
  reads 3.38e-05 where the old hand-typed table said 0.0000.

## Qwen weights claim tested with a self-converted GGUF

- Converted the HF safetensors of Qwen2.5-0.5B-Instruct (commit 7ae5576) to
  F16 with `convert_hf_to_gguf.py` from the llama.cpp source bundled in the
  llama-cpp-python 0.3.37 sdist (downloaded from PyPI, SHA-256 checked
  against PyPI's). The converter needed `sentencepiece` (only to find that
  Qwen has no SentencePiece model and fall back to its BPE vocabulary); it
  was installed into a separate folder on PYTHONPATH, not into the project
  venv. Output: `models/qwen2.5-0.5b-instruct-f16-selfconv.gguf` (git-ignored;
  hash in `docs/figures/qwen_selfconv_tensors.json`).
- `scripts/compare_gguf_tensors.py`: every tensor vs a reference (HF
  safetensors for the Qwen2 layout, or another GGUF). Self-converted: every
  tensor bit-identical to HF after rounding to F16. Official: every
  attention, MLP and norm weight differs; biases, embeddings, head and final
  norm match.
- `scripts/qwen_rescaling_check.py`: q and k of the official file differ from
  HF only by a scale moved into the norm (products agree to F16 rounding);
  v, o, gate, up and down still differ after undoing any rescaling. No claim
  is made about how the file was produced.
- New setup `llama.cpp f16 selfconv cpu` (Qwen only). On the 129 prompts it is
  as close to HF fp32 as the other models' 16-bit files: the engine is fine,
  the published GGUF is the difference. docs/qwen_16bit_gap.md and
  docs/results.md updated; generated tables throughout.
- The self-converted GGUF is not in `model_files.json` (it is not from a
  repository), so collect_runs warns that it cannot be verified. Choice
  (conservative): keep the warning rather than add a local file to a list
  meant for repository files; its hash is recorded in the comparison file.

## Which results used an official Qwen GGUF; provenance of every GGUF

- Every GGUF used was compared tensor by tensor with its model's HF weights
  (`docs/gguf_provenance.md`): Qwen directly against the safetensors, the
  other four against the HF weights converted to f32 by llama.cpp's own
  converter. All official Qwen files (0.5B: five types; 1.5B: Q8_0) hold
  different weights; every file of SmolLM2, Granite, Pythia and GPT-2 holds
  the HF weights (some quantized via a F16 intermediate).
- Qwen 0.5B files made here from the HF weights: F16 (converter), Q8_0, Q6_K,
  Q5_K_M, Q4_K_M (`scripts/quantize_gguf.py`, llama.cpp's own quantizer,
  default recipes). Run on the 129 prompts (and Q8_0 on the varied set) as
  setups `llama.cpp <type> selfconv cpu`.
- Qwen2.5-1.5B: F16 converted and Q8_0 quantized here; the layer comparison
  re-run with it (bf16 reference, run alone). docs/layers_1.5b.md rewritten
  around a table filled from `docs/figures/layer_drift.json`.
- Choices (conservative):
  - official-file results are kept and labelled "official GGUF, different
    weights" in every filled table, rather than replaced; the deeper
    analysis (analysis.json) is not recomputed with the self-converted
    files, only labelled;
  - older write-ups get a notice at the top instead of being rewritten;
  - the Pareto chart and recommender are rebuilt in the speed-benchmark
    change, from the new speed numbers only.
- Converter environment: its own pinned transformers 4.57.6 and
  sentencepiece in a separate folder (the project's transformers 5 renames a
  Pythia config key the converter reads). Qwen, SmolLM2 and Granite outputs
  were byte-identical with either version. GPT-2 needed a one-line fix to a
  copy of the converter (it tried to convert the attention-mask buffers,
  which are not weights).
- `layer_summary.py --out` writes labelled summaries to JSON (old usage
  unchanged). The layer drift and provenance files need the model files or
  saved layer CSVs, so, like qwen_16bit_gap.json, they are not rebuilt by
  reproduce.py.

## Clean speed benchmark

- `scripts/bench_clean.py`: every CPU setup of every model (36 setups,
  including the five self-converted Qwen files), 5 runs each, each a fresh
  process with benchmark.py's own measurement, all 180 runs in one shuffled
  order (seed 0). Waits for a quiet CPU before each run and logs the
  machine's state before and after (`results/bench-clean-log.jsonl`).
  Temperature and a changing clock are not available under WSL.
- `scripts/summarise_clean_speed.py` -> `docs/figures/speed_clean.json`:
  mean, SD, median, IQR, range per setup, the change from the earlier 5-run
  and first 3-run medians, and the machine-state summary. Tables in
  docs/benchmarking.md and docs/results.md.
- Pareto charts (`pareto.py --bench-file benchmark-clean.json`, copied to
  `docs/figures/pareto-<model>-clean.*`) and the recommender evaluation
  (`recommender_eval_clean.json`) rebuilt from these numbers only. pareto.py
  labels official Qwen setups "different weights".
- Qwen official Q8_0 is still well below the first session's median; the
  doc lists possible explanations without choosing one. llama.cpp shows a
  large run-to-run spread on every model; HF and ONNX much less.
- Choice (conservative): process names seen in the state log are kept only
  in the raw log; the committed summary keeps how often another process (all
  were the code editor's) used more than 5% of a core.
- During the benchmark only file edits and one sub-second test run were done.

## Qwen analyses with the self-converted files; speed sessions; recommender ties

- `benchmark.analysis_config(model, kind)` names the llama.cpp setup the
  analyses use: for Qwen2.5-0.5B the self-converted Q8_0 / F16, for every
  other model the usual file. `deep_analysis.py`, `results_figures.py`,
  `sample_size.py` and `q8_error_analysis.py` use it; each output records
  the setup (`q8_setup`) and keeps the official Qwen file's results apart
  (`qwen_official`, `varied_official`, `*_official`) for comparison. The
  other four models' numbers are unchanged (checked against the committed
  files before overwriting them).
- `deep_analysis.py` adds bootstrap 95% intervals to the three AUCs
  (prompts resampled, 2,000 times, seed 0). They show that Granite's and
  GPT-2's last-layer AUCs exclude 0.5, in opposite directions.
- Docs: results.md ("What changed for Qwen", model order, layer-gap table,
  shared prompts), prompt_count.md (its hand-typed tables are now
  generated), q8_error_analysis.md, gguf_provenance.md, notices in
  three_models.md and sample_size.md. The AUC definition in results.md
  said "smaller layer gap"; the code measures a larger one (fixed).
- Speed: results.md now says speeds are only comparable within one session
  (table speed_sessions) and summarises the run-to-run spread per engine
  (speed_spread). Correction to the entry above: HF and ONNX Runtime are
  usually narrow, but a few of their setups have one slow run.
- `recommend.py` returns `confident` (added key) and, when another passing
  setup's speed range overlaps the pick's, prints no single winner; the
  docs table shows "tie: ...". `recommend_eval.evaluate()` is used by
  reproduce.py, which now also checks recommender_eval_clean.json.

## Pareto fronts without the different-weights files

- `pareto.py`: official GGUF setups of models whose published GGUF holds
  different weights (benchmark.different_weights: Qwen2.5) take no part in
  computing the front (`front_of`). Choice (conservative: keeps the data
  visible, labelled): they are drawn as hollow grey points labelled
  "different weights", not removed, and the table says "left out (different
  weights)" for them. Captions in results.md and sample_size.md say so.
- Rebuilt every committed Qwen chart (129prompts, variants, clean). Qwen's
  clean front lost the official Q6_K; it is now Q5_K_M, Q8_0 and F16
  (self-converted) and HF fp32. The 129-prompt chart's front is HF fp32 only.
- The other models' charts came out the same except one dark-mode style
  line (palette slots added later); those files were left as committed.

## GPU run script for Colab or Kaggle (not run on a GPU)

- `scripts/gpu_colab.sh` (new): one command for a fresh Colab or Kaggle GPU
  session. It reads the torch and llama-cpp-python pins from
  requirements.txt, installs the CUDA 12.8 torch build, every other pin,
  bitsandbytes and llama-cpp-python compiled with CUDA, prints the GPU
  check, then runs `gpu_run.py`.
- `scripts/gpu_run.py` (rewritten): the five CPU models, not two. Each
  model's Q8_0 GGUF is downloaded at the commit in model_files.json and
  checked (size and SHA-256); a file that still does not match stops the
  run. Results are zipped under `gpu/` with `gpu_env.json` (versions, GPU,
  failed steps) and `gpu_pip_freeze.txt`. `--dry-run` runs the same steps on
  CPU with a tiny model.
- Tested without a GPU: `tests/test_gpu_run.py` (arguments, manifest
  entries, download logic with a stand-in download, no-GPU refusal with the
  GPU check replaced, zip layout, HF version check, bash syntax) and the
  dry run end to end. Never run: any GPU step. docs/gpu_run.md lists both.
- Choices (conservative):
  - Qwen uses the official Q8_0 on the GPU (it is the file in the manifest
    for the GPU setup); its result must be labelled "different weights"
    and kept out of fronts and picks, as on the CPU. A self-converted file
    is not in the manifest with a download source, so it was not used.
  - `llama.cpp q8 cpu` is not in the GPU setups: the CPU numbers already
    exist, and cloud CPU speeds would not be comparable anyway.
  - HF weights are not pinned to a commit in the download; instead the
    script compares the commit it used with the CPU runs' commit and
    prints "DIFFERS" if they are not the same.
  - bitsandbytes stays unpinned (it needs a GPU); its version is recorded.
  - `pareto.py` stops with an error when only the reference finished; this
    was left as is, because gpu_run.py reports that step as failed.
  - `gpu_run.py` is only ever run with `--dry-run` on the laptop: its torch
    sees the laptop GPU, and the laptop work is CPU only.

## Consistency audit of the docs

Every doc was read against the result files (`docs/figures/*.json`,
`results/<model>/*.json`) and the limits: 4 changed Qwen prompts, the 129
and 105 prompt sets, speeds comparable only within one session, model
ranking not stable across prompt sets. Numbers typed by hand in the older
write-ups were recomputed from the result files; all matched. Fixed:
- README: the status line said "three small models from two families"
  (five models, five families, prompt sets of 21, 105 and 129); "int4 is
  further from fp32 than any other setup" now says it was run only on the
  GPU, for Qwen, on 21 prompts.
- results.md: "the prose gives no numbers of its own" was false (it repeats
  the changed-prompt counts, which a test checks); Limitations now list the
  few changed prompts and the unstable ranking.
- report_outline.md named two tables that no longer exist (`recommender`;
  `speed` is the older benchmarking table); now `recommender_clean`,
  `speed_clean`, `speed_spread`, `speed_sessions`, plus the Qwen tables.
- benchmarking.md: correctness "on the same 21 prompts" and "Known limits"
  (small Qwen models, 21/129 prompts) were out of date.
- noise_floor.md: 540 rows (the file has 800, five models); the "for scale"
  Q8-to-bf16 ratio uses Qwen's official file and now says so (also added to
  the inventory in gguf_provenance.md, with the GPU script's Qwen setup).
- more_models.md: the GPT-2-vs-Qwen comparison is the official Qwen file;
  speeds are from one earlier session.
- second_model.md: "Q8 is a best trade-off on both Pareto charts" no longer
  holds for Qwen's redrawn chart.
- three_models.md: figure captions said three models (the rebuilt figures
  show five); speed ratios are within each model's session.
- thread_noise.md: bf16/Q8 KLs "about 1e-3 and 1e-2" (1e-2 was Qwen's
  official file); now the five-model range.
- qwen_16bit_gap.md: "Q8_0 minus F16 ... is small for Qwen" referred to the
  official files, but the table it points to now uses the self-converted
  ones. It also called the attention biases identical; one of them differs
  at float32 rounding (`qwen_selfconv_tensors.json`), as the page says
  earlier; both places now agree.
- CHANGELOG.md, release_checklist.md and usage.md still described PR #3 on
  `claude/work` as unmerged.

Unsure, left as is (listed rather than guessed):
- NOTES.md is a dated log; older entries keep statements that later entries
  supersede. It was not rewritten.
- The older write-ups (second_model, three_models, more_models, sample_size,
  recommender_eval) keep hand-typed official-Qwen numbers under their
  notices. They match the result files but are not generated tables.
- results.md "Translation and reasoning prompts tend to be higher": true on
  Qwen and Granite, only partly on SmolLM2 and GPT-2; "tend to" may be too
  strong.
- CHANGELOG.md does not list the work since #4.

## README: one model through two engines, checked from a fresh clone

- New `scripts/get_gguf.py FILE`: downloads one GGUF from the manifest at its
  pinned commit and checks size and SHA-256 (a wrong file on disk is
  downloaded again with `force_download`); `--list` shows the files. Before,
  the README's download line used `hf_hub_download` with no hash check, and
  `verify_models.py` fails whenever any manifest file is missing, so it does
  not help a new user.
- README quick start: a new "One model through two engines" section
  (SmolLM2-360M, HF fp32 vs llama.cpp Q8_0, `difftest compare`) that says
  how to read the output and where it is saved.
- Choice (conservative): the first run uses SmolLM2, not the scripts'
  default Qwen, because Qwen's official GGUF holds different weights; the
  CLI defaults (Person B's `difftest/cli.py`) were not changed.
- Checked from a fresh clone in a new venv: install from requirements.txt
  (pip reused cached wheels, so llama.cpp was not compiled again), the
  download, and the compare run (about 46 s on this laptop). Its result
  equals the first-21-prompt SmolLM2 numbers in
  `docs/figures/sample-compare-smollm2-360m.md`. The HF model came from the
  local Hugging Face cache, not a new download.
- Not changed: `correctness.py` prints a "skip ... no saved run" line for
  every known setup that was not run; the README says this is expected.
