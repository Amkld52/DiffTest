# Bigger sample: 129 prompts instead of 21

> **Qwen note (added later).** Every Qwen llama.cpp number on this page comes
> from the official Qwen GGUF files, which hold different weights from the HF
> model they are compared with. Those numbers measure the weight difference
> plus the engine, not the engine alone. Files made from the HF weights, and
> what changes with them: `docs/gguf_provenance.md`.
> Exception: the generated tables on this page label their Qwen rows. The
> table of prompts needed ("How many prompts until the mean is precise")
> uses Qwen's self-converted Q8_0 file.

The first correctness results used 21 prompts (3-4 per category). This
repeats them on 129 prompts: the same 21 plus 108 new ones, 18 per category
(`scripts/extended_prompts.py`), with 95% bootstrap confidence intervals.

**Limits, stated first.** One model (Qwen2.5-0.5B-Instruct, Hub commit
`7ae5576`), one machine (a laptop under WSL2), CPU only. The GPU setups (HF
fp16, int8, int4) were not re-run, so for them only the 21-prompt numbers
exist. 129 short prompts written by us are still a small, hand-made sample.

## How it was measured

```
CUDA_VISIBLE_DEVICES="" python scripts/collect_runs.py --prompt-set extended
python scripts/correctness.py --prompt-set extended   # adds CIs and per-category
python scripts/sample_compare.py                       # 21 vs new 108 vs all 129
python scripts/pareto.py --prompt-set extended
```

- Reference: HF fp32 on CPU. 16 greedy new tokens per prompt.
- Setups run: llama.cpp Q8 (CPU) and ONNX Runtime fp32 (CPU). HF int8/int4
  raise "needs a CUDA GPU" without one; HF fp16/fp32 on GPU were left out
  because this run was CPU only.
- **Confidence interval (CI):** resample the prompts with replacement 10,000
  times, take the mean each time, and keep the middle 95%
  (`difftest.bench.bootstrap_ci`). It shows how much the mean could move with
  a different prompt sample of the same size and kind. It says nothing about
  other models, machines or kinds of prompt.
- **Reproducibility check:** the new runs contain the old 21 prompts as
  p001-p021. For HF fp32 and llama.cpp Q8 their logits and tokens are
  bit-identical to the old saved runs (21/21). So the old and new numbers
  differ only because of the new prompts.

## Overall: 21 prompts against 129

| setup | prompts | mean KL [95% CI] | top-1 [95% CI] | token match [95% CI] |
|---|---|---|---|---|
| llama.cpp Q8 | first 21 | 0.0332 [0.0183, 0.0538] | 0.90 [0.76, 1.00] | 0.58 [0.42, 0.74] |
| llama.cpp Q8 | new 108 only | 0.0291 [0.0237, 0.0352] | 0.90 [0.83, 0.95] | 0.50 [0.43, 0.57] |
| llama.cpp Q8 | all 129 | 0.0298 [0.0244, 0.0357] | 0.90 [0.84, 0.95] | 0.51 [0.45, 0.57] |
| ONNX Runtime fp32 | all 129 | 2.3e-11 | 1.00 | 1.00 |
| HF int8 (GPU) | 21 only | 0.0144 [0.0099, 0.0194] | 0.90 [0.76, 1.00] | 0.63 |
| HF int4 (GPU) | 21 only | 0.3427 [0.2344, 0.4625] | 0.71 [0.52, 0.90] | 0.31 |
| HF fp16 (GPU) | 21 only | 0.0000 [0.0000, 0.0001] | 1.00 | 1.00 |

The "new 108 only" row is the fairest check: those prompts played no part in
the earlier conclusions.

## Per category, llama.cpp Q8

| category | 21 prompts: n, mean KL [CI], top-1 | 129 prompts: n, mean KL [CI], top-1 [CI] |
|---|---|---|
| english | 4, 0.071 [0.012, 0.163], 0.75 | 22, 0.034 [0.019, 0.054], 0.95 [0.86, 1.00] |
| code | 4, 0.022 [0.003, 0.054], 0.75 | 22, 0.015 [0.008, 0.024], 0.86 [0.73, 1.00] |
| numbers | 4, 0.028 [0.008, 0.047], 1.00 | 22, 0.042 [0.026, 0.062], 0.95 [0.86, 1.00] |
| hindi | 3, 0.016 [0.005, 0.027], 1.00 | 21, 0.023 [0.013, 0.036], 0.90 [0.76, 1.00] |
| arabic | 3, 0.023 [0.012, 0.043], 1.00 | 21, 0.030 [0.023, 0.038], 0.86 [0.71, 1.00] |
| chinese | 3, 0.032 [0.017, 0.050], 1.00 | 21, 0.034 [0.025, 0.047], 0.86 [0.71, 1.00] |

## Do the conclusions change?

**These stand:**
- llama.cpp Q8 is close to HF fp32 but clearly not the same: mean KL about
  0.03 (CI 0.024-0.036, now about 3 times narrower) and the first token
  differs on about 1 prompt in 10. The 21-prompt estimate (0.033) sits inside
  the new interval.
- ONNX Runtime fp32 matches HF fp32 to rounding (KL about 1e-11) on all 129
  prompts.
- On the 21 prompts, int4's interval (0.23-0.46) is far from int8's
  (0.010-0.019). "int4 is much further off than int8" is therefore not
  just a small-sample accident, even at n=21 (one model, GPU, not re-run here).

**These change:**
- English is not the worst category for llama.cpp Q8. On 4 prompts it looked
  worst (0.071), but on 22 it is mid-pack (0.034). One prompt, "Roses are
  red, violets are" (KL 0.206, the largest of all 129), carried the
  4-prompt mean; the other three were 0.002-0.042.
- Non-English prompts are not free of first-token changes. On 3 prompts each,
  Hindi, Arabic and Chinese showed top-1 = 1.00. With about 21 each, they
  are 0.86-0.90, like the rest.
- Token match is a bit lower than first measured (0.58 to 0.51). With 16
  tokens, one early difference changes the rest of the text, so this number
  moves a lot between prompts.

**New, with a caution:**
- Code has the lowest mean KL (0.015, CI 0.008-0.024) and numbers the highest
  (0.042, CI 0.026-0.062). Their intervals do not overlap. With six categories
  compared, one such gap could still be chance, so treat it as a lead to check
  on another model, not a finding.

## Best trade-offs (CPU setups, 129 prompts)

![Speed vs correctness, 129 prompts](figures/pareto-qwen2.5-0.5b-129prompts.svg)

Table: [figures/pareto-qwen2.5-0.5b-129prompts.md](figures/pareto-qwen2.5-0.5b-129prompts.md).
**Chart redrawn later.** The llama.cpp Q8 point here is the official Qwen
file, which holds different weights from the HF model. It is now drawn as a
hollow grey point labelled "different weights" and takes no part in the
front, so the front holds only the HF fp32 reference. The text below was
written before that change and still calls llama.cpp Q8 a best trade-off.

llama.cpp Q8 (about 49 tokens/s) and the HF fp32 reference (about 10) are the
two best trade-offs. ONNX fp32 is as correct as the reference but slightly
slower.

Speeds are **not** re-measured here. They come from the earlier
`benchmark.py --runs 3` on the same laptop (5 prompts, 32 tokens). In an
earlier session llama.cpp measured 19-36 tokens/s instead, so its speed lead
over HF fp32 on CPU is clear, but its exact size is not.

## What 129 prompts can and cannot detect

The tables below are generated by `scripts/fill_docs.py` from
`docs/figures/detectable.json` (`scripts/detectable.py`) and
`docs/figures/sample_size.json` (`scripts/sample_size.py`). All comparisons
are against HF fp32 on the 129 prompts, with 95% bootstrap intervals over
prompts.

**How precisely each setup's error is known.** A difference between a setup
and the reference smaller than about the half-width cannot be told apart
from 0 with these prompts:

<!-- table: detectable_setups -->
| model | setup | mean KL: CI half-width | top-1: CI half-width |
|---|---|---|---|
| Qwen2.5-0.5B | llama.cpp F16/BF16 (official GGUF, different weights) | 0.00498 | 0.05 |
| Qwen2.5-0.5B | llama.cpp Q8_0 (official GGUF, different weights) | 0.00563 | 0.05 |
| Qwen2.5-0.5B | llama.cpp Q6_K (official GGUF, different weights) | 0.00598 | 0.05 |
| Qwen2.5-0.5B | llama.cpp Q5_K_M (official GGUF, different weights) | 0.0109 | 0.062 |
| Qwen2.5-0.5B | llama.cpp Q4_K_M (official GGUF, different weights) | 0.0308 | 0.066 |
| Qwen2.5-0.5B | ONNX Runtime fp32 | 8.89e-12 | 0 |
| Qwen2.5-0.5B | llama.cpp F16 (self-converted) | 1.6e-06 | 0.012 |
| Qwen2.5-0.5B | llama.cpp Q8_0 (self-converted) | 0.000739 | 0.027 |
| Qwen2.5-0.5B | llama.cpp Q6_K (self-converted) | 0.00241 | 0.043 |
| Qwen2.5-0.5B | llama.cpp Q5_K_M (self-converted) | 0.0111 | 0.054 |
| Qwen2.5-0.5B | llama.cpp Q4_K_M (self-converted) | 0.00995 | 0.054 |
| SmolLM2-360M | llama.cpp Q8_0 | 0.000637 | 0.043 |
| SmolLM2-360M | ONNX Runtime fp32 | 6.95e-13 | 0 |
| Granite-4.0-350M | llama.cpp F16/BF16 | 1.73e-05 | 0 |
| Granite-4.0-350M | llama.cpp Q8_0 | 0.0019 | 0.035 |
| Granite-4.0-350M | llama.cpp Q6_K | 0.00535 | 0.05 |
| Granite-4.0-350M | llama.cpp Q5_K_M | 0.0145 | 0.058 |
| Granite-4.0-350M | llama.cpp Q4_K_M | 0.0394 | 0.07 |
| Granite-4.0-350M | ONNX Runtime fp32 | 1.1e-12 | 0 |
| Pythia-410M | llama.cpp F16/BF16 | 1.85e-05 | 0 |
| Pythia-410M | llama.cpp Q8_0 | 0.000223 | 0.012 |
| Pythia-410M | llama.cpp Q6_K | 0.00193 | 0.043 |
| Pythia-410M | llama.cpp Q5_K_M | 0.00321 | 0.058 |
| Pythia-410M | llama.cpp Q4_K_M | 0.0118 | 0.066 |
| Pythia-410M | ONNX Runtime fp32 | 2.76e-10 | 0 |
| GPT-2-Medium | llama.cpp F16/BF16 | 1.17e-06 | 0 |
| GPT-2-Medium | llama.cpp Q8_0 | 0.00314 | 0.07 |
| GPT-2-Medium | llama.cpp Q6_K | 0.032 | 0.085 |
| GPT-2-Medium | llama.cpp Q5_K_M | 0.0322 | 0.085 |
| GPT-2-Medium | llama.cpp Q4_K_M | 0.0336 | 0.085 |
| GPT-2-Medium | ONNX Runtime fp32 | 7.04e-12 | 0 |
<!-- /table -->

**Can 129 prompts tell neighbouring llama.cpp precisions apart?** These are
paired differences in mean KL (same prompts, so each prompt's difference is
resampled), between each file and the next higher precision:

<!-- table: detectable -->
| model | difference | mean KL difference | 95% CI | half-width | detectable (CI excludes 0) |
|---|---|---|---|---|---|
| Qwen2.5-0.5B (official GGUF, different weights) | q8 - f16 | 0.00335 | [0.00127, 0.00553] | 0.00213 | yes |
| Qwen2.5-0.5B (official GGUF, different weights) | q6_k - q8 | 0.000245 | [-0.00264, 0.00304] | 0.00284 | no |
| Qwen2.5-0.5B (official GGUF, different weights) | q5_k_m - q6_k | 0.0312 | [0.0222, 0.0412] | 0.00948 | yes |
| Qwen2.5-0.5B (official GGUF, different weights) | q4_k_m - q5_k_m | 0.0357 | [0.0168, 0.0663] | 0.0248 | yes |
| Qwen2.5-0.5B | q8 selfconv - f16 selfconv | 0.00406 | [0.00339, 0.00486] | 0.000739 | yes |
| Qwen2.5-0.5B | q6_k selfconv - q8 selfconv | 0.0116 | [0.00963, 0.0136] | 0.00199 | yes |
| Qwen2.5-0.5B | q5_k_m selfconv - q6_k selfconv | 0.035 | [0.026, 0.0454] | 0.00971 | yes |
| Qwen2.5-0.5B | q4_k_m selfconv - q5_k_m selfconv | 0.016 | [0.00527, 0.0256] | 0.0102 | yes |
| Granite-4.0-350M | q8 - f16 | 0.00546 | [0.00391, 0.0077] | 0.0019 | yes |
| Granite-4.0-350M | q6_k - q8 | 0.0238 | [0.0193, 0.0289] | 0.00481 | yes |
| Granite-4.0-350M | q5_k_m - q6_k | 0.0361 | [0.026, 0.048] | 0.011 | yes |
| Granite-4.0-350M | q4_k_m - q5_k_m | 0.121 | [0.0895, 0.158] | 0.034 | yes |
| Pythia-410M | q8 - f16 | 0.00151 | [0.0013, 0.00173] | 0.000215 | yes |
| Pythia-410M | q6_k - q8 | 0.00962 | [0.00797, 0.0116] | 0.00184 | yes |
| Pythia-410M | q5_k_m - q6_k | 0.00734 | [0.00462, 0.0104] | 0.00287 | yes |
| Pythia-410M | q4_k_m - q5_k_m | 0.0364 | [0.0272, 0.0472] | 0.00999 | yes |
| GPT-2-Medium | q8 - f16 | 0.0252 | [0.0222, 0.0285] | 0.00314 | yes |
| GPT-2-Medium | q6_k - q8 | 0.234 | [0.204, 0.264] | 0.0299 | yes |
| GPT-2-Medium | q5_k_m - q6_k | 0.00195 | [-0.00737, 0.011] | 0.00916 | no |
| GPT-2-Medium | q4_k_m - q5_k_m | 0.00153 | [-0.0129, 0.0157] | 0.0143 | no |
<!-- /table -->

**How many prompts until the mean is precise, and until orders are stable**
(subsampling, `docs/prompt_count.md`):

<!-- table: prompt_count -->
| model | Q8_0 mean KL (129) | CI width / mean at 129 | prompts until CI width / mean <= 0.5 | prompts until Q8_0-vs-bf16 order is stable |
|---|---|---|---|---|
| Qwen2.5-0.5B (self-converted) | 0.00407 | 0.36 | 60 | 10 |
| SmolLM2-360M | 0.00319 | 0.41 | 100 | 10 |
| Granite-4.0-350M | 0.00554 | 0.66 | not reached | 10 |
| Pythia-410M | 0.00162 | 0.27 | 40 | 10 |
| GPT-2-Medium | 0.0253 | 0.25 | 40 | no bf16 data |
<!-- /table -->

What this means:
- **Can detect:** differences between setups whose interval excludes 0 in the
  table above. Each row says whether it does.
- **Can detect:** whether a setup changes the top token at all, when it does
  so on more than a few prompts.
- **Cannot detect:** differences smaller than the half-widths in the first
  table, for example between two setups that are both close to the reference.
- **Cannot reliably estimate:** the mean KL of a heavy-tailed setup. One
  outlier prompt dominates (Granite, `docs/prompt_count.md`).
- **Cannot cover:** anything about other prompt types, longer outputs,
  other models or other machines. The intervals cover prompt-to-prompt
  variation only.
- **Qwen:** its llama.cpp rows compare different weights, not only engines
  (`docs/qwen_16bit_gap.md`).
