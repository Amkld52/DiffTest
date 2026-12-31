# Bigger sample: 129 prompts instead of 21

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
llama.cpp Q8 (about 49 tokens/s) and the HF fp32 reference (about 10) are the
two best trade-offs. ONNX fp32 is as correct as the reference but slightly
slower.

Speeds are **not** re-measured here. They come from the earlier
`benchmark.py --runs 3` on the same laptop (5 prompts, 32 tokens). In an
earlier session llama.cpp measured 19-36 tokens/s instead, so its speed lead
over HF fp32 on CPU is clear, but its exact size is not.
