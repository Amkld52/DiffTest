# Noise floor on 129 prompts, two models (data only)

How far apart are two setups that should give the same answer? These
numbers are inputs for the noise thresholds. **They are not thresholds**:
choosing limits from them is Person B's part of the project.

**Limits.** Two small models (Qwen2.5-0.5B, SmolLM2-360M), one laptop,
CPU only, 129 short prompts (`scripts/extended_prompts.py`), the last prompt
token only, 16 generated tokens. GPU noise (fp32 GPU kernels, fp16) is not
in this data. The 21-prompt GPU numbers are in NOTES.md ("Activation noise
floor").

## What was compared

Everything is compared with the saved HF fp32 CPU run of the same model
(`scripts/noise_stats.py`):

| comparison | what changes | expected |
|---|---|---|
| rerun | nothing: HF fp32 CPU again, in a new process | identical |
| onnx | the engine (ONNX Runtime fp32 CPU) | rounding only |
| bf16 | the precision (HF bf16 CPU) | small, real changes |

Metrics, per prompt:
- `rel_l2` for each layer's hidden state: size of the difference divided by
  the size of the reference vector (0 = identical).
- `cos_dist` = 1 - cosine for each layer.
- For the next-token logits: `kl` = KL(reference ‖ other), and
  `top1_diff` = 1 if the most likely token changed.

For each (model, comparison, layer, metric), the table
[figures/noise_stats.csv](figures/noise_stats.csv) holds the mean, the 95th
and 99th percentile over the 129 prompts, and the max (800 rows; the file
also holds Granite-4.0-350M, Pythia-410M and GPT-2 Medium, added later and
summarised in `docs/results.md`). With 129
values, the 99th percentile lies between the two largest values, so it is
nearly the max. For `top1_diff` only the mean (the share of prompts) is
meaningful.

## Summary

**Rerun: exactly 0** for every layer, metric and prompt on both models. The
CPU reference is bit-for-bit repeatable across processes. (`cos_dist` shows
about ±2e-16 there; that is float64 rounding in computing the cosine itself.)

**Relative L2 per layer** (mean / 95th / 99th percentile over prompts):

| model | comparison | layer 1 | middle layer | last hidden layer | after final norm |
|---|---|---|---|---|---|
| Qwen2.5-0.5B | onnx | 3.2e-6 / 6.0e-6 / 7.2e-6 | 2.9e-6 / 6.0e-6 / 9.5e-6 (L12) | 1.8e-6 / 4.0e-6 / 5.0e-6 (L23) | 2.2e-6 / 5.2e-6 / 6.3e-6 |
| SmolLM2-360M | onnx | 3.7e-7 / 7.5e-7 / 1.4e-6 | 9.1e-7 / 1.4e-6 / 1.7e-6 (L16) | 7.4e-7 / 1.1e-6 / 1.5e-6 (L31) | 1.0e-6 / 1.6e-6 / 1.8e-6 |
| Qwen2.5-0.5B | bf16 | 0.014 / 0.024 / 0.035 | 0.018 / 0.027 / 0.030 (L12) | 0.017 / 0.030 / 0.038 (L23) | 0.022 / 0.035 / 0.055 |
| SmolLM2-360M | bf16 | 0.004 / 0.007 / 0.008 | 0.011 / 0.016 / 0.018 (L16) | 0.010 / 0.013 / 0.017 (L31) | 0.014 / 0.021 / 0.025 |

**Next-token logits:**

| model | comparison | KL mean | KL p95 | KL p99 | KL max | top token changed |
|---|---|---|---|---|---|---|
| Qwen2.5-0.5B | onnx | 2.3e-11 | 7.5e-11 | 1.5e-10 | 5.5e-10 | 0 of 129 |
| SmolLM2-360M | onnx | 4.3e-12 | 1.2e-11 | 1.9e-11 | 2.2e-11 | 0 of 129 |
| Qwen2.5-0.5B | bf16 | 1.8e-3 | 4.6e-3 | 1.4e-2 | 1.6e-2 | 3 of 129 (2.3%) |
| SmolLM2-360M | bf16 | 5.0e-4 | 1.3e-3 | 2.5e-3 | 2.8e-3 | 1 of 129 (0.8%) |

## What the data shows

- **Three clear levels**, on both models: rerun 0; another fp32 engine about
  1e-6 to 1e-5 per layer and about 1e-11 KL; bf16 about 1e-2 per layer and
  about 1e-3 KL. bf16's per-layer difference is about 1,000 to 10,000 times
  the engine difference.
- **The tail is wider than the mean.** For bf16 on Qwen, the 99th
  percentile of relative L2 after the final norm is 2.5 times the mean
  (0.055 vs 0.022), and the worst prompt reaches 0.12. KL's 99th percentile
  is about 8 times its mean. The mean alone understates how far normal
  prompts spread.
- **The noise level depends on the model.** bf16 moves SmolLM2's layers by
  60% as much as Qwen's, and its KL by about a quarter. ONNX's rounding is
  about 2 to 9 times smaller on SmolLM2, depending on the layer. So noise numbers measured
  on one model do not carry over to another unchanged.
- **bf16 noise grows with depth on SmolLM2** (0.4% at layer 1 to 1.0-1.4% in
  later layers). On Qwen it is already 1.4% at layer 1.
- **bf16 can change the top token.** That happened on 3 Qwen prompts and 1
  SmolLM2 prompt, even though bf16 is often treated as harmless.
- **For scale** (from `docs/second_model.md`, not a threshold): llama.cpp Q8's
  mean KL is about 17 times bf16's on Qwen (0.030 vs 0.0018) and about 6
  times on SmolLM2 (0.0032 vs 0.0005). Qwen's 0.030 is the official Qwen
  GGUF, which holds different weights from the HF model; with a Q8_0 made
  from the HF weights the gap to bf16 is much smaller (`docs/results.md`,
  main results).
- **Consistency check:** Qwen's bf16 mean over all layers, 1.6e-2, matches
  the earlier 21-prompt figure measured with bf16 on the GPU (1.6e-2).

## Reproduce

```
CUDA_VISIBLE_DEVICES="" python scripts/noise_stats.py      # Qwen2.5-0.5B
CUDA_VISIBLE_DEVICES="" python scripts/noise_stats.py \
    --model HuggingFaceTB/SmolLM2-360M-Instruct --gguf models/smollm2-360m-instruct-q8_0.gguf
```

Needs the saved 129-prompt HF fp32 and ONNX runs (`collect_runs.py
--prompt-set extended`). The rerun and bf16 runs are collected the first
time (about 5 minutes per model) and reused after that.
