# DiffTest results: same model, different inference setups

This page summarises what DiffTest has measured so far, for readers outside
the project. Every number comes from a saved result file, and each section
says which one. Files under `results/` are produced by the scripts and kept
out of git because they are large. The committed copies, recomputed from the
saved runs, are in `docs/figures/`:
- `results_summary.json` (`scripts/results_figures.py`)
- `analysis.json` (`scripts/deep_analysis.py`)
- `noise_stats.csv` (`scripts/noise_stats.py`)
- `sample_size.json` (`scripts/sample_size.py`)

`python scripts/reproduce.py` rebuilds them all from the saved runs and
checks every number.

## What DiffTest measures

A language model can be run by different software ("inference stacks") and
at different numeric precisions. Each choice trades accuracy for speed or
memory. DiffTest runs the *same* model and the *same* prompts through
several setups and measures how far each one's output is from a reference
run: Hugging Face Transformers at full 32-bit precision (fp32) on the CPU.
It only detects and explains differences; it does not change the engines.

| measure | meaning | identical outputs give |
|---|---|---|
| **KL divergence** | how different the two probability distributions over the next token are (reference vs setup) | 0 |
| **top-1 agreement** | share of prompts where the most likely next token is the same | 1.00 |
| **token match** | share of the 16 generated tokens (greedy decoding) that are the same at the same position | 1.00 |
| **relative L2** | size of the difference between two hidden states at a layer, divided by the size of the reference's | 0 |

Each mean comes with a **95% bootstrap confidence interval (CI)**: the
prompts are resampled 10,000 times and the middle 95% of the resampled means
is kept. The CI shows how much a mean could move with a different set of
prompts of the same kind. It says nothing about other models or machines.

## Setups

| setup | engine | precision | where |
|---|---|---|---|
| HF fp32 (reference) | Hugging Face Transformers 5.23 | 32-bit float | CPU |
| ONNX Runtime fp32 | ONNX Runtime 1.32 (model exported from PyTorch) | 32-bit float | CPU |
| HF bf16 | Hugging Face Transformers | 16-bit bfloat | CPU |
| llama.cpp Q8 | llama.cpp via llama-cpp-python 0.3.37 | 8-bit weights (GGUF Q8_0) | CPU |
| HF fp16, int8, int4 | Hugging Face Transformers (+ bitsandbytes) | 16-, 8-, 4-bit | GPU (Qwen, 21 prompts only) |

All setups decode greedily with no repetition penalty, stop at any of the
model's stop tokens, and see exactly the same token ids. That was checked on
every prompt for every model. Any difference therefore comes from the engine
and the precision, not from the settings.

## Models

| model | family / architecture | parameters | layers | vocabulary | Hub commit | GGUF from |
|---|---|---|---|---|---|---|
| Qwen/Qwen2.5-0.5B-Instruct | Qwen (Alibaba) | 0.5B | 24 | 151,936 | 7ae5576 | publisher |
| HuggingFaceTB/SmolLM2-360M-Instruct | SmolLM2 (Llama-style) | 360M | 32 | 49,152 | a10cc15 | publisher |
| ibm-granite/granite-4.0-350m | Granite (IBM) | 350M | 28 | 100,352 | bd8a149 | publisher |
| EleutherAI/pythia-410m | Pythia (GPT-NeoX) | 410M | 24 | 50,304 | 9879c9b | community (mradermacher) |
| openai-community/gpt2-medium | GPT-2 | 355M | 24 | 50,257 | 6dcaa7a | community (mradermacher) |

A sixth model, H2O Danube3-500M, was left out: its official HF tokenizer and
official GGUF give different token ids for the same text, so the engines
would not see the same input (`docs/more_models.md`).

## Prompt sets

- **129 prompts in six categories** (English, code, numbers, Hindi, Arabic,
  Chinese; 21-22 each): the original 21 (`scripts/category_prompts.py`) plus
  108 (`scripts/extended_prompts.py`). These are short unfinished sentences
  or lines of code, such as "The capital of France is". All the setups above
  ran on them.
- **105 varied prompts in five new categories** (`scripts/varied_prompts.py`,
  21 each): long (several sentences of context), instruction, JSON, reasoning
  and translation. They run to 245 tokens. HF fp32 and llama.cpp Q8 ran on
  them for all five models.

## Main results (CPU, 129 prompts)

Source: `docs/figures/results_summary.json` (from `results/<model>/runs-extended/`,
cross-checked against `results/<model>/correctness-extended.json`).

| model | setup | mean KL [95% CI] | top-1 [95% CI] | token match |
|---|---|---|---|---|
| Qwen2.5-0.5B | llama.cpp Q8 | 0.0298 [0.0244, 0.0357] | 0.90 [0.84, 0.95] | 0.51 |
| Qwen2.5-0.5B | HF bf16 | 0.0018 [0.0014, 0.0022] | 0.98 [0.95, 1.00] | 0.82 |
| Qwen2.5-0.5B | ONNX fp32 | 2.3e-11 | 1.00 | 1.00 |
| SmolLM2-360M | llama.cpp Q8 | 0.0032 [0.0026, 0.0039] | 0.94 [0.89, 0.98] | 0.74 |
| SmolLM2-360M | HF bf16 | 0.0005 [0.0004, 0.0006] | 0.99 [0.98, 1.00] | 0.84 |
| SmolLM2-360M | ONNX fp32 | 4.3e-12 | 1.00 | 1.00 |
| Granite-4.0-350M | llama.cpp Q8 | 0.0055 [0.0040, 0.0078] | 0.96 [0.92, 0.99] | 0.76 |
| Granite-4.0-350M | HF bf16 | 0.0009 [0.0007, 0.0010] | 0.99 [0.98, 1.00] | 0.88 |
| Granite-4.0-350M | ONNX fp32 | 7.3e-12 | 1.00 | 1.00 |
| Pythia-410M | llama.cpp Q8 | 0.0016 [0.0014, 0.0019] | 0.99 [0.98, 1.00] | 0.84 |
| Pythia-410M | HF bf16 | 0.0089 [0.0073, 0.0109] | 0.91 [0.86, 0.96] | 0.67 |
| Pythia-410M | ONNX fp32 | 1.5e-9 | 1.00 | 1.00 |
| GPT-2-Medium | llama.cpp Q8 | 0.0253 [0.0222, 0.0285] | 0.79 [0.72, 0.86] | 0.43 |
| GPT-2-Medium | ONNX fp32 | 3.3e-11 | 1.00 | 1.00 |

GPT-2 has no bf16 row: bf16 on this CPU took 20-40 s per prompt for GPT-2,
too slow for the time limit (`docs/more_models.md`).

![Mean KL vs HF fp32 by setup, five models, log scale](figures/kl-by-setup.svg)

**What this shows**
- **Same precision, another engine: effectively identical.** ONNX Runtime
  fp32 differs from HF fp32 by 4e-12 to 1.5e-9 KL. Every top token and every
  generated token is the same, on all five models.
- **llama.cpp Q8 changes outputs, by an amount that depends on the model.**
  The models fall into two groups (paired comparisons below):
  - **Qwen and GPT-2:** mean KL about 0.025-0.03. They cannot be told apart.
  - **SmolLM2, Granite and Pythia:** 0.0016-0.0055.

  The top token changes on 1 (Pythia) to 27 (GPT-2) of 129 prompts.
- **bf16 is usually closer to fp32 than Q8, but not always.** On Qwen,
  SmolLM2 and Granite, Q8's KL is 6-17 times bf16's. On Pythia, bf16 is
  further off (KL 0.0089 vs 0.0016, 11 top-token changes vs 1). So
  "16-bit is safer than 8-bit" does not hold for every model. Note that
  this compares two engines (HF bf16, llama.cpp Q8). On Qwen, llama.cpp's
  own 16-bit GGUF is almost as far from fp32 as its Q8, so Qwen's llama.cpp
  gap is not about bit width. The cause is that the official Qwen GGUF
  holds different weights from the HF release (`docs/qwen_16bit_gap.md`).
- **Token match falls quickly.** Once one generated token differs, the rest
  of the text follows a different path. So token match is much lower than
  top-1.

### GPU setups (Qwen2.5-0.5B, 21 prompts only)

Source: `results/Qwen--Qwen2.5-0.5B-Instruct/correctness.json` (same method,
reference HF fp32 CPU). These were not re-run on the 129 prompts;
`docs/gpu_run.md` describes how, but that guide is untested.

| setup | mean KL [95% CI] | top-1 [95% CI] | token match |
|---|---|---|---|
| HF fp32, GPU | 0.0000 | 1.00 | 1.00 |
| HF fp16, GPU | 0.0000 [0.0000, 0.0001] | 1.00 | 1.00 |
| HF int8, GPU | 0.0144 [0.0099, 0.0194] | 0.90 [0.76, 1.00] | 0.63 |
| HF int4, GPU | 0.3427 [0.2344, 0.4625] | 0.71 [0.52, 0.90] | 0.31 |
| llama.cpp Q8, CPU (same 21) | 0.0332 [0.0183, 0.0538] | 0.90 [0.76, 1.00] | 0.58 |

int4 is far further off than any other setup: its whole interval is above
every other setup's, even on 21 prompts.

## By prompt category (llama.cpp Q8)

Source: `docs/figures/results_summary.json`: `per_category` (129 prompts)
and `varied.per_category` (105 varied prompts). The CIs for every cell are
in that file.

Six original categories, mean KL:

| category | Qwen2.5-0.5B | SmolLM2-360M | Granite-4.0-350M | Pythia-410M | GPT-2-Medium |
|---|---|---|---|---|---|
| english | 0.0338 | 0.0027 | 0.0099 | 0.0023 | 0.0300 |
| code | 0.0153 | 0.0040 | 0.0049 | 0.0016 | 0.0174 |
| numbers | 0.0421 | 0.0018 | 0.0025 | 0.0017 | 0.0212 |
| hindi | 0.0231 | 0.0030 | 0.0056 | 0.0011 | 0.0100 |
| arabic | 0.0303 | 0.0035 | 0.0046 | 0.0015 | 0.0295 |
| chinese | 0.0341 | 0.0041 | 0.0056 | 0.0014 | 0.0438 |

![llama.cpp Q8 mean KL per category, 129 prompts](figures/q8-kl-by-category.svg)

Five varied categories, mean KL [95% CI]:

| category | Qwen2.5-0.5B | SmolLM2-360M | Granite-4.0-350M | Pythia-410M | GPT-2-Medium |
|---|---|---|---|---|---|
| long | 0.0129 [0.0099, 0.0163] | 0.0027 [0.0022, 0.0032] | 0.0032 [0.0023, 0.0042] | 0.0016 [0.0011, 0.0022] | 0.0288 [0.0183, 0.0426] |
| instruction | 0.0290 [0.0188, 0.0420] | 0.0059 [0.0042, 0.0078]* | 0.0070 [0.0048, 0.0095] | 0.0028 [0.0015, 0.0050] | 0.0242 [0.0195, 0.0291] |
| json | 0.0250 [0.0054, 0.0505] | 0.0019 [0.0005, 0.0042] | 0.0026 [0.0010, 0.0045] | 0.0014 [0.0008, 0.0020] | 0.0095 [0.0041, 0.0158] |
| reasoning | 0.0399 [0.0265, 0.0576] | 0.0038 [0.0026, 0.0052] | 0.0224 [0.0113, 0.0397] | 0.0021 [0.0016, 0.0027] | 0.0306 [0.0262, 0.0347] |
| translation | 0.0605 [0.0344, 0.0925] | 0.0119 [0.0051, 0.0210] | 0.0120 [0.0066, 0.0201] | 0.0016 [0.0011, 0.0020] | 0.0174 [0.0146, 0.0204] |
| **all 105** | 0.0335 [0.0252, 0.0429] | 0.0052 [0.0036, 0.0073]* | 0.0094 [0.0064, 0.0136] | 0.0019 [0.0015, 0.0024] | 0.0221 [0.0189, 0.0257] |
| top-1 (all 105) | 0.88 | 0.95* | 0.93 | 1.00 | 0.89 |

\* SmolLM2: 104 prompts. One instruction prompt (p041, "Give two reasons
why people keep plants at home.\n\n1.") is left out because SmolLM2's GGUF
tokenizes its "\n\n" as one token where HF uses two, so the engines did not
see the same input (`scripts/check_gguf_tokens.py`). With it, the numbers were
0.0054 overall, 0.0069 for instructions and top-1 0.94. Every other model's
GGUF gives HF's token ids on all 234 prompts.

![llama.cpp Q8 mean KL per category, 105 varied prompts](figures/q8-kl-varied-by-category.svg)

- **The model matters more than the category.** The ranking of models is
  the same on both prompt sets. The varied set's overall means are close to
  the 129-prompt ones (Qwen 0.0335 vs 0.0298, Pythia 0.0019 vs 0.0016).
- **Long prompts are not harder.** The long category is the lowest or
  near-lowest on four of the five models (GPT-2 is the exception).
- **Translation and reasoning prompts tend to be higher.** Translation is
  the highest for Qwen and SmolLM2, and reasoning for Granite (0.0224) and
  GPT-2. On Pythia every category is about the same.
- **Small groups mislead.** On the first 21 prompts, English looked like
  Qwen's worst category because of one prompt ("Roses are red, violets are",
  KL 0.206). With 22 English prompts it is mid-range (`docs/sample_size.md`).

## Deeper analysis

Source: `docs/figures/analysis.json` (`scripts/deep_analysis.py`, llama.cpp
Q8 vs HF fp32, 129 prompts).

**(a) Paired comparisons.** Each prompt's KL difference between two models,
with a bootstrap CI:
- **Qwen vs GPT-2:** +0.0045 [-0.0014, +0.0109]. The interval contains 0, so
  they are tied.
- **SmolLM2 vs Granite:** -0.0024 [-0.0046, -0.0007]. Small but consistent.
- **Every other pair:** the interval excludes 0.
- **Within a model** (Q8 minus bf16): positive on Qwen, SmolLM2 and Granite,
  and negative on Pythia (-0.0073 [-0.0091, -0.0058]).

**(b) Where generated text first differs (Q8):**

| model | all 16 tokens identical | differs at the first token | median first difference | tokens still matching after it |
|---|---|---|---|---|
| Qwen2.5-0.5B | 23% | 10% | token 4 | 10% |
| SmolLM2-360M | 55% | 6% | token 6 | 9% |
| Granite-4.0-350M | 61% | 4% | token 4 | 12% |
| Pythia-410M | 67% | 1% | token 6 | 21% |
| GPT-2-Medium | 20% | 21% | token 2 | 13% |

Once the text diverges, it rarely comes back: only 9-21% of the remaining
positions match.

**(c) What predicts a change of the top token?** The **reference's own
margin** (top-1 minus top-2 probability) separates prompts whose top token
changed from those whose didn't, with AUC 0.85-0.95. AUC is the chance that a
changed prompt has a smaller margin than an unchanged one; 0.5 is no signal.
Changed prompts had a median margin of 0.004-0.021, unchanged ones 0.07-0.35.
The **layer deviation**, by contrast, is weak. The mean over layers gives
AUC 0.41-0.63, about chance. The last layer alone gives 0.34-0.78; the 0.78
is Granite, which has only 5 changed prompts.
GPT-2 shows this most clearly: it has the smallest layer gap of all five
models (about 1% relative L2) but one of the largest output changes. Pythia
has only one changed prompt, so its AUC means little.

![Reference margin of each prompt; orange where Q8 changed the top token](figures/margin-vs-change.svg)

**(d) Which prompts diverge most.** Three prompts are in the top 10 for three
of the five models: "这本书很", "import numpy as np … print(x." and "Roses
are red, violets are". Chance would give about 0.8 shared per pair of
models. Prompt length barely relates to KL (Spearman -0.38 to +0.06). Low
reference confidence does (-0.15 to -0.62 against the margin).

**(e) What the noise floor says about which differences are real.**
- **Q8 vs engine noise:** on every model, 100% of Q8's per-prompt KLs are
  above the 99th percentile of the ONNX-vs-HF (engine) KL. None of Q8's
  differences is engine rounding.
- **Q8 vs bf16:** against bf16's 95th percentile, 64-86% of Q8's prompts
  are above it on Qwen, SmolLM2 and Granite, and 0% on Pythia.
- **bf16 vs engine noise:** bf16 itself is above the engine noise on every
  prompt.

## Inside the model: differences by layer

Source: `docs/figures/results_summary.json`, `layers` (mean over 129
prompts, last prompt token).

![Mean relative L2 from HF fp32 at every layer, three setups, five models](figures/layer-gap.svg)

The setups sit at separate levels on every model:
- ONNX fp32 at about 1e-6.
- bf16 at about 1e-2.
- Q8 a few times above bf16. GPT-2 is the exception, at about 0.5-1.2%.

Q8's gap appears in the first layer (Qwen), or over the first few layers
(the others), and then stays roughly level. It does not build up through
the whole depth. (Qwen2.5-1.5B with a bf16 reference looks like
Qwen2.5-0.5B: `docs/layers_1.5b.md`.)

## Noise floor

Source: `docs/figures/noise_stats.csv`, write-up in `docs/noise_floor.md`.
These are differences between setups that should give the same answer.
They are inputs for choosing thresholds, not thresholds.

| model | rerun (new process) | ONNX fp32: layer rel. L2 / KL mean | bf16: layer rel. L2 / KL mean / KL p99 |
|---|---|---|---|
| Qwen2.5-0.5B | exactly 0 | 2.6e-6 / 2.3e-11 | 1.6e-2 / 1.8e-3 / 1.4e-2 |
| SmolLM2-360M | exactly 0 | 8.1e-7 / 4.3e-12 | 9.9e-3 / 5.0e-4 / 2.5e-3 |
| Granite-4.0-350M | exactly 0 | 1.0e-6 / 7.3e-12 | 1.2e-2 / 8.7e-4 / 2.7e-3 |
| Pythia-410M | exactly 0 | 7.3e-6 / 1.5e-9 | 2.2e-2 / 8.9e-3 / 4.5e-2 |
| GPT-2-Medium | exactly 0 | 3.8e-7 / 3.3e-11 | not measured |

"Layer rel. L2" is the mean over the hidden layers.

## How many prompts are enough?

Source: `docs/figures/sample_size.json` (`scripts/sample_size.py`): 300
random subsets per size, drawn from the 129 prompts.

![95% CI width relative to the mean, against the number of prompts](figures/sample-size.svg)

- **To rank clearly different models**, 10 prompts are enough. Every pair
  of models whose difference is clear at 129 prompts keeps its order in at
  least 95% of subsets from n=10. The exception is SmolLM2 vs Granite, which
  needs 30.
- **To tell whether Q8 is worse or better than bf16** on one model, 10
  prompts are enough on every model measured.
- **To pin down the size of the error** (95% CI narrower than half the
  mean), it takes 40 prompts for Pythia and GPT-2, 80 for Qwen and 100 for
  SmolLM2. Granite never gets there: one prompt with a KL about 21 times its
  mean dominates any subset that contains it.
- **Agreement between subsets is not the same as a true order.** "Qwen vs
  GPT-2 is stable from n=80" only means subsets agree with the full sample.
  The full-sample difference itself is not distinguishable from 0.

## Speed and the recommender

Source: `results/<model>/benchmark.json` (`benchmark.py --runs 3`: 5
prompts, 32 new tokens, median of 3 timings in each of 3 fresh processes).
Generated tokens per second on this laptop's CPU, median (slowest-fastest):

| model | llama.cpp Q8 | HF fp32 | ONNX fp32 |
|---|---|---|---|
| Qwen2.5-0.5B | 49.1 (46.7-50.0) | 10.0 (9.9-10.1) | 9.4 (9.4-9.7) |
| SmolLM2-360M | 57.5 (52.0-62.4) | 14.9 (14.7-15.7) | 9.6 (9.4-9.7) |
| Granite-4.0-350M | 57.4 (56.1-57.8) | 15.8 (15.8-16.5) | 10.3 (10.3-10.5) |
| Pythia-410M | 35.4 (34.9-36.0) | 13.0 (13.0-13.0) | 8.3 (8.2-8.3) |
| GPT-2-Medium | 33.6 (33.2-34.0) | 11.6 (11.0-11.8) | 8.0 (7.7-8.1) |

**The recommender** (`scripts/recommend.py`, or `difftest recommend`)
takes correctness limits from the user, for example "mean KL at most X and
top-1 at least Y". It drops every setup outside them, with the reason, and
recommends the fastest one that is left. Speeds whose ranges overlap over
several runs are reported as a tie. A setup with NaN results or no
correctness result never passes. DiffTest does not choose the limits; that
is the separate threshold work. As an example only, with made-up limits of
mean KL ≤ 0.01 and top-1 ≥ 0.9 on the 129 prompts:
- **Qwen:** it rejects llama.cpp Q8 (KL 0.0298; top-1 116/129 = 0.899) and
  recommends HF fp32.
- **SmolLM2 and Granite:** it recommends llama.cpp Q8.

The same limits give different answers on different models.

## Limitations

- **Five small models** (355M-500M parameters) from five families. Larger
  models may behave differently; the 1.5B layer check is the only larger
  data point.
- **One machine** (a laptop under WSL2), **CPU only** for the 129- and
  105-prompt results. GPU numbers exist only for Qwen on 21 prompts.
- **Short hand-written prompts** (up to 245 tokens) and 16 generated tokens.
  Long documents, long outputs and sampling (non-greedy) decoding are not
  covered.
- **Hidden states are compared at the last prompt token only.**
- **The GGUF files come from different sources** (publishers for three
  models, a community quantiser for two), possibly made in different ways.
  That may explain part of the differences between models.
- **Speed varies between sessions** on a laptop. A separate llama.cpp run
  on Qwen measured 19-36 tokens/s, against 49 here. Compare speeds within one
  table, not across machines or sessions.
- **Confidence intervals cover prompt-to-prompt variation only.** With many
  models and categories compared, an occasional non-overlap can still be
  chance.

## Reproduce

Setup: README quick start (Python 3.12+, pinned `requirements.txt`). For one
model (repeat with the other `--model/--gguf` pairs; GPT-2 with `noise_stats.py
--comparisons rerun,onnx`):

```
M="--model ibm-granite/granite-4.0-350m --gguf models/granite-4.0-350m-Q8_0.gguf"
CUDA_VISIBLE_DEVICES="" python scripts/collect_runs.py --prompt-set extended $M
CUDA_VISIBLE_DEVICES="" python scripts/collect_runs.py --prompt-set varied $M \
    --only "hf fp32 cpu,llama.cpp q8 cpu"
python scripts/correctness.py --prompt-set extended $M
CUDA_VISIBLE_DEVICES="" python scripts/benchmark.py --runs 3 $M \
    --only "hf fp32 cpu,llama.cpp q8 cpu,onnxruntime fp32 cpu"
CUDA_VISIBLE_DEVICES="" python scripts/noise_stats.py $M
```

Then, once for all models:

```
python scripts/reproduce.py --write    # results_figures, deep_analysis, sample_size
python scripts/reproduce.py            # later: rebuild and check against docs/figures
```

Collection takes about 2-5 minutes per setup and model on this laptop. More
detail: `docs/benchmarking.md`, `docs/sample_size.md`, `docs/three_models.md`,
`docs/more_models.md`, `docs/noise_floor.md`, `docs/layers_1.5b.md`,
`docs/usage.md`.
