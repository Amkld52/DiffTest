# A second model family: SmolLM2-360M-Instruct

> **Qwen note (added later).** Every Qwen llama.cpp number on this page comes
> from the official Qwen GGUF files, which hold different weights from the HF
> model they are compared with. Those numbers measure the weight difference
> plus the engine, not the engine alone. Files made from the HF weights, and
> what changes with them: `docs/gguf_provenance.md`.

Do the Qwen findings hold for a model from another family? Same 129
prompts, same setups, same method as `docs/sample_size.md`.

**Limits.** Two small models (0.5B and 360M), one machine (a laptop, WSL2),
CPU only. The only quantised setup that runs on a CPU here is llama.cpp Q8,
so this says nothing about HF int8 or int4 (GPU only). The Q8 GGUF files come
from each model's publisher and were not made by us in the same way.
SmolLM2 is trained mostly on English, so its Hindi, Arabic and Chinese
outputs are often poor text. This test checks whether the engines agree, not
whether the answers are good, so that is fine, but it is a different kind of
input for each model.

## The model

- `HuggingFaceTB/SmolLM2-360M-Instruct` (Apache-2.0, Llama architecture,
  32 layers, vocabulary 49,152), Hub commit `a10cc15`, 690 MB of weights.
- GGUF: `smollm2-360m-instruct-q8_0.gguf` from
  `HuggingFaceTB/SmolLM2-360M-Instruct-GGUF`, 368 MB.
- Checked before collecting: on all 129 prompts the HF and llama.cpp
  tokenizers give identical token ids (neither adds a start token), and both
  have the same vocabulary size. The runners needed no changes.

## Results: vs HF fp32 on CPU, 129 prompts, 16 new tokens

| model | setup | mean KL [95% CI] | top-1 [95% CI] | token match [95% CI] | max KL |
|---|---|---|---|---|---|
| Qwen2.5-0.5B | llama.cpp Q8 | 0.0298 [0.0244, 0.0357] | 0.90 [0.84, 0.95] | 0.51 [0.45, 0.57] | 0.206 |
| SmolLM2-360M | llama.cpp Q8 | 0.0032 [0.0026, 0.0039] | 0.94 [0.89, 0.98] | 0.74 [0.68, 0.80] | 0.029 |
| Qwen2.5-0.5B | ONNX Runtime fp32 | 2.3e-11 | 1.00 | 1.00 | 0.000 |
| SmolLM2-360M | ONNX Runtime fp32 | 4.3e-12 | 1.00 | 1.00 | 0.000 |

llama.cpp Q8 mean KL per category [95% CI]:

| category | Qwen2.5-0.5B | SmolLM2-360M |
|---|---|---|
| english | 0.0338 [0.0187, 0.0540] | 0.0027 [0.0019, 0.0036] |
| code | 0.0153 [0.0082, 0.0239] | 0.0040 [0.0016, 0.0072] |
| numbers | 0.0421 [0.0255, 0.0623] | 0.0018 [0.0012, 0.0026] |
| hindi | 0.0231 [0.0127, 0.0364] | 0.0030 [0.0020, 0.0042] |
| arabic | 0.0303 [0.0232, 0.0376] | 0.0035 [0.0023, 0.0050] |
| chinese | 0.0341 [0.0249, 0.0470] | 0.0041 [0.0033, 0.0050] |

For SmolLM2 the first 21 prompts and the new 108 agree too (mean KL 0.0041
and 0.0030, intervals overlap): `figures/sample-compare-smollm2-360m.md`.

## Do the findings hold across both families?

**Yes:**
- **ONNX Runtime fp32 is the same model as HF fp32.** KL is about 1e-11 on
  both models, every top token and every generated token agree. A second
  engine at the same precision adds only rounding noise.
- **llama.cpp Q8 is close but not identical.** On both models it changes the
  most likely next token on some prompts: about 1 in 10 for Qwen and 1 in 17
  for SmolLM2. Those intervals overlap, so the two rates cannot be told apart
  with 129 prompts.
- **llama.cpp Q8 is the fastest CPU setup on both** (about 49 and 57
  tokens/s, against about 10 and 15 for HF fp32; Qwen's speeds are from an
  earlier session) and was a best trade-off on both Pareto charts. Qwen's
  chart was redrawn later: its Q8 point is the official file (different
  weights), which no longer takes part in the front (`docs/sample_size.md`).

**No, or not in the same amount:**
- **How much Q8 changes the output depends on the model.** Qwen's mean KL is
  about 9 times SmolLM2's, and the intervals are far apart. Its token match is
  lower too (0.51 vs 0.74). So a KL limit tuned on one model cannot be reused
  on another without measuring. This data does not say why: possible causes
  are the model itself, its vocabulary size (152k vs 49k) or how each GGUF
  was made. None was tested.
- **The per-category pattern does not carry over.** On Qwen, code had the
  lowest KL and numbers the highest (`docs/sample_size.md` already called
  this a lead, not a finding). On SmolLM2, numbers have the lowest KL and
  code and Chinese the highest. So the Qwen pattern belongs to that model, or
  is chance; it is not a general property of Q8.

## Best trade-offs (CPU, 129 prompts)

![Speed vs correctness, SmolLM2-360M](figures/pareto-smollm2-360m-129prompts.svg)

| config | tokens/s (range over 3 runs) | mean KL | top-1 | best trade-off |
|---|---|---|---|---|
| llama.cpp Q8 CPU | 57.5 (52.0-62.4) | 3.2e-03 | 0.94 | yes |
| HF fp32 CPU (reference) | 14.9 (14.7-15.7) | 0 | 1.00 | yes |
| ONNX Runtime fp32 CPU | 9.6 (9.4-9.7) | 4.3e-12 | 1.00 | |

Speed: `benchmark.py --runs 3` on this laptop, measured in this session
(5 prompts, 32 tokens, nothing else running). The Qwen speeds come from an
earlier session, so compare speeds within one model only.

## Reproduce

```
M="--model HuggingFaceTB/SmolLM2-360M-Instruct --gguf models/smollm2-360m-instruct-q8_0.gguf"
CUDA_VISIBLE_DEVICES="" python scripts/collect_runs.py --prompt-set extended $M
python scripts/correctness.py --prompt-set extended $M
python scripts/sample_compare.py $M
CUDA_VISIBLE_DEVICES="" python scripts/benchmark.py --runs 3 $M \
    --only "hf fp32 cpu,llama.cpp q8 cpu,onnxruntime fp32 cpu"
python scripts/pareto.py --prompt-set extended $M
```
