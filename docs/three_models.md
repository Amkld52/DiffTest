# Three model families: is the llama.cpp Q8 error model-dependent?

> **Qwen note (added later).** Every Qwen llama.cpp number on this page comes
> from the official Qwen GGUF files, which hold different weights from the HF
> model they are compared with. Those numbers measure the weight difference
> plus the engine, not the engine alone. Files made from the HF weights, and
> what changes with them: `docs/gguf_provenance.md`.
> The two figures on this page are rebuilt from the saved runs and now show
> Qwen's Q8_0 file converted here from the HF weights; the text and the
> numbers typed on this page still describe the official file. Current
> results: `docs/results.md`.

On two models, llama.cpp Q8's error differed about 9-fold
(`docs/second_model.md`). This adds a third family to see whether that gap
depends on the model. Same 129 prompts, setups, reference and method.

**Limits, first.** Three small models (350M-500M parameters), one laptop,
CPU only, 129 short hand-written prompts. The only quantised setup here is
llama.cpp Q8; HF int8/int4 need a GPU and are not included. Each Q8 GGUF
is the publisher's own file, so they may not all have been made the same
way. Three models are enough to show that the error *varies* between
models. They are not enough to say *why*, or to predict a fourth model.

## The third model

- `ibm-granite/granite-4.0-350m` (IBM, Apache-2.0), Hub commit `bd8a149`,
  672 MB. Transformers calls it `granitemoehybrid`, but this size is a plain
  dense transformer: 28 attention layers, no Mamba layers, no experts. It
  has Granite's own scaling factors (embeddings x12, logits /4) and a
  100,352-token vocabulary.
- GGUF: `granite-4.0-350m-Q8_0.gguf` from `ibm-granite/granite-4.0-350m-GGUF`
  (361 MB).
- Checked before collecting: identical token ids on all 129 prompts (no start
  token on either side), the same vocabulary and the same 29 activation
  entries on both stacks, and the same first generations. The runners needed
  no changes.
- Rejected: TinyLlama-1.1B (2.1 GB, over the 2 GB limit), Gemma-3-270M (gated),
  Pythia-410M (no official GGUF), LFM2-350M (non-standard licence, hybrid
  convolution layers).

## Results: vs HF fp32 on CPU, 129 prompts, 16 new tokens

llama.cpp Q8 (from `results/<model>/correctness-extended.json`):

| model | vocabulary | mean KL [95% CI] | top-1 [95% CI] | token match [95% CI] | max KL |
|---|---|---|---|---|---|
| Qwen2.5-0.5B | 151,936 | 0.0298 [0.0244, 0.0357] | 0.90 [0.84, 0.95] | 0.51 [0.45, 0.57] | 0.206 |
| SmolLM2-360M | 49,152 | 0.0032 [0.0026, 0.0039] | 0.94 [0.89, 0.98] | 0.74 [0.68, 0.80] | 0.029 |
| Granite-4.0-350M | 100,352 | 0.0055 [0.0040, 0.0078] | 0.96 [0.92, 0.99] | 0.76 [0.70, 0.82] | 0.119 |

The same comparison for the two harmless setups (from
`docs/figures/results_summary.json`, computed from the saved runs):

| model | HF bf16 mean KL [95% CI] | ONNX fp32 mean KL | Q8 KL / bf16 KL |
|---|---|---|---|
| Qwen2.5-0.5B | 0.00177 [0.00142, 0.00220] | 2.3e-11 | 17 |
| SmolLM2-360M | 0.00050 [0.00042, 0.00058] | 4.3e-12 | 6.4 |
| Granite-4.0-350M | 0.00087 [0.00075, 0.00100] | 7.3e-12 | 6.4 |

Speed (`benchmark.py --runs 3`, CPU, tokens/s, median and range):

| model | llama.cpp Q8 | HF fp32 | ONNX fp32 |
|---|---|---|---|
| Qwen2.5-0.5B (earlier session) | 49.1 (46.7-50.0) | 10.0 (9.9-10.1) | 9.4 (9.4-9.7) |
| SmolLM2-360M | 57.5 (52.0-62.4) | 14.9 (14.7-15.7) | 9.6 (9.4-9.7) |
| Granite-4.0-350M | 57.4 (56.1-57.8) | 15.8 (15.8-16.5) | 10.3 (10.3-10.5) |

![Mean KL by setup; the rebuilt figure shows all five models](figures/kl-by-setup.svg)

## What it supports

- **The size of Q8's error depends on the model.** Qwen's mean KL is
  about 5 times Granite's and 9 times SmolLM2's, and its interval does not
  overlap either of theirs. Granite's and SmolLM2's intervals only just miss
  each other (0.0039 vs 0.0040), so those two are close.
- **Qwen is the outlier, not SmolLM2.** With two models it was unclear which
  one was unusual. The third model sits near SmolLM2.
- **Qwen's larger llama.cpp error is not about 8-bit rounding.** (Corrected:
  this bullet used to read "Qwen is more sensitive to Q8 than to bf16".) The
  Q8-to-bf16 ratios above compare two different engines: llama.cpp Q8 and HF
  bf16. Later runs of llama.cpp's own 16-bit GGUF show that on Qwen it is
  almost as far from fp32 as Q8 (generated table in
  `docs/q8_error_analysis.md`). Most of Qwen's gap is therefore present
  without 8-bit weights. The cause, found later: the official Qwen GGUF
  holds different weights from the HF release (`docs/qwen_16bit_gap.md`).
- **These hold on all three models:**
  - ONNX Runtime fp32 matches HF fp32 to about 1e-11 KL, with every top
    token and every generated token the same.
  - llama.cpp Q8 changes the top token on 4-10% of prompts (intervals
    overlap, so the three rates cannot be ranked).
  - Q8 is the fastest CPU setup, at 3.6-4.9 times HF fp32's speed (each
    ratio within one model's own session; Qwen's session was earlier).
- **No prompt category is worst on every model.** Numbers have the highest
  Q8 KL on Qwen but the lowest on SmolLM2 and Granite:

![llama.cpp Q8 mean KL per category; the rebuilt figure shows all five models, Qwen self-converted](figures/q8-kl-by-category.svg)

## What it can't say

- **Why** Qwen differs. The three models rank the same way by vocabulary
  size (151k > 100k > 49k) as by Q8 KL and bf16 KL. But three points cannot
  separate vocabulary from training, architecture or how each GGUF was made,
  so this is an observation, not an explanation.
- **Anything about int8/int4**, GPUs, larger models or longer outputs.
- **What a fourth model would show.** A KL limit tuned on these three
  should be re-measured on any new model.

## Reproduce

```
M="--model ibm-granite/granite-4.0-350m --gguf models/granite-4.0-350m-Q8_0.gguf"
CUDA_VISIBLE_DEVICES="" python scripts/collect_runs.py --prompt-set extended $M
python scripts/correctness.py --prompt-set extended $M
CUDA_VISIBLE_DEVICES="" python scripts/benchmark.py --runs 3 $M \
    --only "hf fp32 cpu,llama.cpp q8 cpu,onnxruntime fp32 cpu"
python scripts/pareto.py --prompt-set extended $M
CUDA_VISIBLE_DEVICES="" python scripts/noise_stats.py $M     # bf16 + rerun runs
python scripts/results_figures.py                            # all three models
```
