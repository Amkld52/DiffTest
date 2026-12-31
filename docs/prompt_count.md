# How many prompts are enough?

> **Qwen note (added later).** Every Qwen llama.cpp number on this page comes
> from the official Qwen GGUF files, which hold different weights from the HF
> model they are compared with. Those numbers measure the weight difference
> plus the engine, not the engine alone. Files made from the HF weights, and
> what changes with them: `docs/gguf_provenance.md`.

Source: `docs/figures/sample_size.json` and `docs/figures/sample-size.svg`,
from `scripts/sample_size.py`. Data and statistics only.

**Method.** For each sample size *n* (10 to 129), 300 random subsets of *n*
prompts are drawn without replacement from the 129-prompt runs.
- **Paired draws:** the same prompt ids are used for every model, so model
  comparisons stay paired.
- **Measured on each subset:** the 95% bootstrap CI of llama.cpp Q8's mean
  KL (2,000 resamples), and the order of model pairs and of Q8 vs bf16.
- **Reported:** the median across the 300 subsets.

**Criteria (stated choices; change `STABLE_*` in the script to explore
others):**
- **Precise mean:** the median CI width is at most half the mean (about
  ±25%).
- **Stable order:** at least 95% of subsets keep the order seen on all 129
  prompts.
- **"Smallest n":** the smallest size from which *every larger size also
  passes*.

**Limits.** These are subsets of one set of 129 prompts, so "n = 129" is
the best available, not the truth. One CPU, llama.cpp Q8 only, five small
models.

## Per model

Relative CI width of Q8 mean KL (CI width / mean, median over subsets):

| model | mean KL (129) | n=10 | 15 | 20 | 30 | 40 | 60 | 80 | 100 | 129 | precise from n | Q8 vs bf16 order stable from n |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B | 0.0298 | 0.99 | 0.95 | 0.86 | 0.73 | 0.66 | 0.55 | 0.48 | 0.43 | 0.37 | **80** | 10 |
| SmolLM2-360M | 0.0032 | 1.05 | 0.89 | 0.80 | 0.70 | 0.62 | 0.54 | 0.51 | 0.45 | 0.41 | **100** | 10 |
| Granite-4.0-350M | 0.0055 | 1.12 | 0.94 | 0.86 | 0.75 | 0.74 | 0.74 | 0.92 | 0.80 | 0.66 | **not reached** | 10 |
| Pythia-410M | 0.0016 | 0.77 | 0.67 | 0.62 | 0.53 | 0.47 | 0.40 | 0.35 | 0.31 | 0.27 | **40** | 10 |
| GPT-2-Medium | 0.0253 | 0.79 | 0.69 | 0.60 | 0.50 | 0.44 | 0.36 | 0.32 | 0.28 | 0.25 | **40** | no bf16 data |

![CI width / mean against the number of prompts](figures/sample-size.svg)

## Model pairs (share of subsets keeping the full-sample order of Q8 mean KL)

| pair | n=10 | 15 | 20 | 30 | 40 | 60 | 80 | 100 | 129 | stable from n |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen vs SmolLM2 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 10 |
| Qwen vs Granite | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 10 |
| Qwen vs Pythia | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 10 |
| Qwen vs GPT-2 | 0.62 | 0.68 | 0.71 | 0.74 | 0.78 | 0.89 | 0.97 | 0.99 | 1.00 | 80 (see below) |
| SmolLM2 vs Granite | 0.82 | 0.87 | 0.92 | 0.96 | 0.98 | 1.00 | 1.00 | 1.00 | 1.00 | 30 |
| SmolLM2 vs Pythia | 0.96 | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 10 |
| SmolLM2 vs GPT-2 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 10 |
| Granite vs Pythia | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 10 |
| Granite vs GPT-2 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 10 |
| Pythia vs GPT-2 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 10 |

## What it says

- **Ranking models: 10-30 prompts.** Pairs whose Q8 errors differ several-fold
  keep their order in every subset of 10. SmolLM2 vs Granite (0.0032 vs
  0.0055) needs 30.
- **Q8 worse or better than bf16 on a model: 10 prompts** on each of the four
  models with bf16 data. That includes Pythia, where Q8 is the better of the
  two.
- **The size of the error: 40-100 prompts**, depending on the model. Pythia
  and GPT-2 have the most even per-prompt KLs and get there at 40. Qwen needs
  80 and SmolLM2 100.
- **Granite never gets there, and more prompts can even look worse.** One
  prompt has a KL of 0.119, about 21 times Granite's mean
  (`analysis.json`, `prompts.Granite-4.0-350M.top10`). A subset that
  includes it has a much wider interval. At n=80 most subsets include it,
  which is why the median width rises there. With a heavy-tailed error like
  this, a mean over prompts is a fragile summary. Reporting the median or
  a high percentile next to the mean would help.
- **Agreeing with the full sample is not the same as a real order.** Qwen
  vs GPT-2 is "stable from 80", but their paired difference on all 129
  prompts is +0.0045 [-0.0014, +0.0109] (`analysis.json`), which includes 0.
  Subsets only reproduce the full sample's order. They cannot show that it
  is the true order.

## How this could be used

As guidance for a first look at a new model, not as a rule:
- **To ask "is this setup clearly worse than that one?":** a few dozen
  prompts are likely enough.
- **To quote "the error is X":** 100 or more, and check the per-prompt
  distribution for outliers.
- **To compare two models whose errors are within about a factor of two:**
  far more than 129 prompts, or a paired test with an interval.
