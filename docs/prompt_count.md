# How many prompts are enough?

> **Qwen note (updated).** Qwen's numbers on this page now come from a Q8_0
> file converted here from the HF weights ("self-converted"), because the
> official Qwen GGUF files hold different weights (`docs/gguf_provenance.md`).
> The earlier version used the official file; "What changed" below says
> which conclusions changed.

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

<!-- table: prompt_count_widths -->
| model | mean KL (129) | n=10 | n=15 | n=20 | n=30 | n=40 | n=60 | n=80 | n=100 | n=129 | precise from n | Q8_0 vs bf16 order stable from n |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B (self-converted) | 0.0041 | 0.86 | 0.75 | 0.68 | 0.58 | 0.52 | 0.45 | 0.48 | 0.43 | 0.36 | 60 | 10 |
| SmolLM2-360M | 0.0032 | 1.05 | 0.89 | 0.80 | 0.70 | 0.62 | 0.54 | 0.51 | 0.45 | 0.41 | 100 | 10 |
| Granite-4.0-350M | 0.0055 | 1.12 | 0.94 | 0.86 | 0.75 | 0.74 | 0.74 | 0.92 | 0.80 | 0.66 | not reached | 10 |
| Pythia-410M | 0.0016 | 0.77 | 0.67 | 0.62 | 0.53 | 0.47 | 0.40 | 0.35 | 0.31 | 0.27 | 40 | 10 |
| GPT-2-Medium | 0.025 | 0.79 | 0.69 | 0.60 | 0.50 | 0.44 | 0.36 | 0.32 | 0.28 | 0.25 | 40 | no bf16 data |
<!-- /table -->

![CI width / mean against the number of prompts](figures/sample-size.svg)

## Model pairs (share of subsets keeping the full-sample order of Q8 mean KL)

<!-- table: prompt_count_pairs -->
| pair | n=10 | n=15 | n=20 | n=30 | n=40 | n=60 | n=80 | n=100 | n=129 | stable from n |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B (self-converted) vs SmolLM2-360M | 0.69 | 0.72 | 0.82 | 0.82 | 0.88 | 0.96 | 0.99 | 1.00 | 1.00 | 60 |
| Qwen2.5-0.5B (self-converted) vs Granite-4.0-350M | 0.64 | 0.70 | 0.72 | 0.77 | 0.82 | 0.94 | 0.96 | 1.00 | 1.00 | 80 |
| Qwen2.5-0.5B (self-converted) vs Pythia-410M | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 10 |
| Qwen2.5-0.5B (self-converted) vs GPT-2-Medium | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 10 |
| SmolLM2-360M vs Granite-4.0-350M | 0.82 | 0.87 | 0.92 | 0.96 | 0.98 | 1.00 | 1.00 | 1.00 | 1.00 | 30 |
| SmolLM2-360M vs Pythia-410M | 0.96 | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 10 |
| SmolLM2-360M vs GPT-2-Medium | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 10 |
| Granite-4.0-350M vs Pythia-410M | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 10 |
| Granite-4.0-350M vs GPT-2-Medium | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 10 |
| Pythia-410M vs GPT-2-Medium | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 10 |
<!-- /table -->

## What it says

- **Ranking models: 10 prompts for clearly different models, more than 129
  for the closest.** Pairs whose Q8 errors differ several-fold keep their order in
  every subset of 10. Close pairs need more: SmolLM2 vs Granite, Qwen vs
  SmolLM2 and Qwen vs Granite only become stable at tens of prompts (last
  column), and for the two Qwen pairs even 129 prompts cannot show which is
  larger (see the last point).
- **Q8 worse or better than bf16 on a model: 10 prompts** on each of the four
  models with bf16 data. That includes Pythia, where Q8 is the better of the
  two.
- **The size of the error: tens of prompts to 100**, depending on the model
  (column "precise from n"). Pythia and GPT-2 have the most even per-prompt
  KLs and get there first.
- **Granite never gets there, and more prompts can even look worse.** One
  prompt's KL is many times Granite's mean
  (`analysis.json`, `prompts.Granite-4.0-350M.top10`). A subset that
  includes it has a much wider interval. At n=80 most subsets include it,
  which is why the median width rises there. With a heavy-tailed error like
  this, a mean over prompts is a fragile summary. Reporting the median or
  a high percentile next to the mean would help.
- **Agreeing with the full sample is not the same as a real order.** Qwen
  vs SmolLM2 and Qwen vs Granite become "stable" within 129 prompts, but
  their paired differences on all 129 prompts include 0 (`docs/results.md`,
  "Paired comparisons between models"). Subsets only reproduce the full
  sample's order. They cannot show that it is the true order.

## What changed

With Qwen's official Q8_0 file (the earlier version of this page), Qwen's
error was several times SmolLM2's and Granite's, so those pairs were
stable from the smallest subsets, and Qwen vs GPT-2 was the close pair that
needed many more prompts. With the self-converted file it is the other way
round (numbers in the table):

<!-- table: qwen_pairs -->
| Qwen2.5-0.5B minus | official Q8_0: difference in mean KL [95% CI] | self-converted Q8_0: difference [95% CI] | official: order stable from n prompts | self-converted: stable from n |
|---|---|---|---|---|
| SmolLM2-360M | 0.0266 [0.0213, 0.0324], excludes 0 | 0.000879 [-7.74e-05, 0.00183], includes 0 | 10 | 60 |
| Granite-4.0-350M | 0.0242 [0.0185, 0.0303], excludes 0 | -0.00148 [-0.00379, 0.000271], includes 0 | 10 | 80 |
| Pythia-410M | 0.0282 [0.0228, 0.0341], excludes 0 | 0.00244 [0.00173, 0.00327], excludes 0 | 10 | 10 |
| GPT-2-Medium | 0.00452 [-0.00143, 0.0109], includes 0 | -0.0212 [-0.0244, -0.0182], excludes 0 | 80 | 10 |
<!-- /table -->

How many prompts Qwen's own mean needs also changed (table "What changed
for Qwen" in `docs/results.md`). The other four models' numbers are
unchanged.

## How this could be used

As guidance for a first look at a new model, not as a rule:
- **To ask "is this setup clearly worse than that one?":** a few dozen
  prompts are likely enough.
- **To quote "the error is X":** 100 or more, and check the per-prompt
  distribution for outliers.
- **To compare two models whose errors are within about a factor of two:**
  far more than 129 prompts, or a paired test with an interval.
