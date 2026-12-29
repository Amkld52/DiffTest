# Benchmarking: speed against correctness

How DiffTest measures speed and correctness for every model, stack and
precision, and how the two are combined into the best trade-offs. Everything
here is implemented in `difftest/bench.py`, `difftest/collect.py` and the
scripts listed at the end.

## Pipeline

```
collect_runs.py  ->  results/<model>/runs/<config>/     outputs, saved once
correctness.py   ->  results/<model>/correctness.json   no model needed
benchmark.py     ->  results/<model>/benchmark.json     speed and memory
pareto.py        ->  results/<model>/pareto.md, .svg    best trade-offs
recommend.py         fastest setup inside limits you give
```

Outputs are saved once (`difftest.collect`), so correctness can be
recomputed in seconds, and every run records what produced it: the exact
model version (Hub commit, or SHA-256 of a GGUF file), library versions,
machine and decoding settings.

## Speed (`difftest.bench.measure_speed`)

Measured the same way for every runner:

- **Warm-up.** One untimed call before timing; first calls pay for caches and
  GPU kernel loading.
- **Repeats.** Three timed repeats inside a process; the median is reported.
- **GPU sync.** GPU calls return before the GPU has finished, so the clock
  stops only after `torch.cuda.synchronize()`.
- **One configuration per process.** Each run is a fresh Python process, so
  memory and caches never carry over between configurations.
- **Repeated runs.** `--runs N` starts N fresh processes per configuration
  and records the median and the slowest-to-fastest range. On a laptop the
  range is wide (we have seen 36 vs 51 tokens/s for the same setup), so
  speeds are only compared over several runs.

Measured per configuration:

| field | meaning |
|---|---|
| `load_s` | time for `runner.load()` |
| `latency_ms` | one forward pass (`get_logits`) per prompt, median |
| `tokens_per_s` | greedy generation, new tokens / time, median |
| `tokens_per_s_min`, `_max` | slowest and fastest run |
| `peak_ram_mb` | peak RAM of the whole process (`ru_maxrss`) |
| `peak_gpu_mb` | peak GPU memory allocated by PyTorch (HF on CUDA only) |

`peak_gpu_mb` is PyTorch's allocator only; it does not cover memory used by
other libraries or the CUDA context.

## Correctness (`scripts/correctness.py`)

Against a reference (HF fp32 on CPU), on the same 21 prompts in six
categories (English, code, numbers, Hindi, Arabic, Chinese):

| field | meaning |
|---|---|
| `mean_kl`, `max_kl` | KL(reference \|\| setup) of the next-token distribution |
| `top1` | share of prompts where the most likely next token agrees |
| `token_match` | share of the 16 greedily generated tokens that match |

All runners decode greedily with no repetition penalty and stop at any stop
token, so differences come from the engines and precisions, not settings.

## Noise floor

The **noise floor** is the largest mean KL among setups that keep the
reference's precision but change the hardware or engine: HF fp32 on GPU and
ONNX Runtime fp32. Those differences are rounding, not a change in what the
model computes. A setup's correctness is reported as a multiple of this floor.

Which multiple is acceptable is a product decision (Person B's thresholds);
the benchmark only measures.

## Best trade-offs (`difftest.bench.pareto_front`)

Setup A **dominates** B when A is at least as fast and at least as correct
(mean KL no higher), and strictly better in one. The **Pareto front** is the
set of setups nothing dominates. Speeds are medians over runs; two setups
whose speed ranges overlap cannot honestly be ranked by speed.

## Scripts

| script | does |
|---|---|
| `collect_runs.py` | save outputs for every configuration |
| `correctness.py` | KL, top-1, token match from saved runs |
| `benchmark.py --runs 3` | speed and memory, isolated processes |
| `pareto.py` | table and chart of the best trade-offs |
| `recommend.py --max-mean-kl X --min-top1 Y` | fastest setup within limits |
| `noise_layers.py` | per-layer activation noise floor |
| `sample_compare.py` | first 21 vs new 108 vs all 129 prompts, with CIs |

All accept `--model` and `--gguf` to switch model. `collect_runs.py`,
`correctness.py`, `pareto.py` and `recommend.py` also take
`--prompt-set extended`: the 21 prompts plus 108 more
(`scripts/extended_prompts.py`), saved in `runs-extended/` and
`*-extended.json/.md/.svg`, so the 21-prompt results stay as they were.

## Uncertainty

`correctness.py` gives every mean (KL, top-1, token match) a 95% bootstrap
confidence interval over prompts (`difftest.bench.bootstrap_ci`), overall and
per category. The interval covers prompt-to-prompt variation only, not other
models or machines. Results for 129 prompts: [sample_size.md](sample_size.md).

## Known limits

- One machine (laptop GPU, WSL2), small Qwen models, 21 prompts (129 for the
  CPU setups of Qwen2.5-0.5B).
- llama.cpp runs CPU-only here (the installed build has no CUDA).
- Speed varies run to run; compare ranges, not single numbers.
- fp32 on CPU for models above about 1B needs more RAM than this machine has.
