# Layer comparison on Qwen2.5-1.5B (llama.cpp Q8_0 vs Hugging Face)

How far llama.cpp Q8_0's hidden states are from Hugging Face's at every
layer, on the larger model, next to the same measurement on Qwen2.5-0.5B.

**Correction.** The first version of this page used the official Qwen Q8_0
GGUF files. Those hold different weights from the HF models
(`docs/gguf_provenance.md`), so the gap it reported mixed the weight
difference with the engine. The comparison was re-run with Q8_0 files made
here from the HF weights ("self-converted": `convert_hf_to_gguf.py`, then
`scripts/quantize_gguf.py`). Both are shown below; only the self-converted
rows measure Q8_0 in llama.cpp.

**Limits.** One machine, CPU only, the 21 category prompts (3-4 per
category), the last prompt token only. For 1.5B the Hugging Face side is
**bf16, not fp32**: HF fp32 for 1.5B does not fit in this laptop's free
memory (an earlier attempt crashed the session).

## Results

Mean relative L2 difference over the hidden layers (layer 1 up to the last
layer before the final norm), by prompt category. Filled by
`scripts/fill_docs.py` from `docs/figures/layer_drift.json`
(`scripts/layer_summary.py --out`, from the CSVs of `scripts/compare_layers.py`):

<!-- table: layer_drift -->
| comparison | layers | english | code | numbers | hindi | arabic | chinese | all | largest at layer |
|---|---|---|---|---|---|---|---|---|---|
| 0.5B, official Q8_0 GGUF, fp32 reference | 1-23 | 0.083 | 0.071 | 0.071 | 0.1 | 0.075 | 0.063 | 0.077 | 12 |
| 0.5B, official Q8_0 GGUF, bf16 reference | 1-23 | 0.084 | 0.072 | 0.072 | 0.1 | 0.076 | 0.064 | 0.078 | 12 |
| 1.5B, official Q8_0 GGUF, bf16 reference | 1-27 | 0.077 | 0.064 | 0.082 | 0.1 | 0.067 | 0.061 | 0.075 | 5 |
| 0.5B, self-converted Q8_0, fp32 reference | 1-23 | 0.027 | 0.022 | 0.023 | 0.027 | 0.021 | 0.019 | 0.023 | 23 |
| 0.5B, self-converted Q8_0, bf16 reference | 1-23 | 0.031 | 0.027 | 0.029 | 0.034 | 0.025 | 0.023 | 0.028 | 12 |
| 1.5B, self-converted Q8_0, bf16 reference | 1-27 | 0.029 | 0.022 | 0.026 | 0.035 | 0.027 | 0.022 | 0.027 | 5 |
<!-- /table -->

- **With the HF weights the Q8_0 gap is much smaller** than the official
  files showed, on both model sizes.
- **Is a bf16 reference good enough?** Compare the two self-converted 0.5B
  rows (fp32 and bf16 reference). With the official files, Q8_0's gap was so
  large that bf16's own error hardly moved it. With the self-converted file,
  Q8_0's gap is of a similar size to bf16's own error, so switching the
  reference changes the result visibly. The 1.5B row therefore measures
  Q8_0's error and bf16's error together, not Q8_0 alone. On 0.5B that
  combination is larger than Q8_0's gap from fp32 (compare the two rows);
  for 1.5B there is no fp32 row to check this.
- **Layer numbering lines up** (`check_layers.py`, both models, with both
  the official and the self-converted files): for every
  llama.cpp layer *i*, the closest HF layer is *i*, never *i-1* or *i+1*.

**What this does not say.** Earlier notes compared output KL between 0.5B
and 1.5B using the official files; those numbers compare different weights
and are not used here.

## Reproduce

```
CUDA_VISIBLE_DEVICES="" python scripts/compare_layers.py \
    --gguf models/qwen2.5-0.5b-instruct-q8_0-selfconv.gguf \
    --out results/layer_compare_selfconv.csv
CUDA_VISIBLE_DEVICES="" python scripts/compare_layers.py --precision bf16 \
    --gguf models/qwen2.5-0.5b-instruct-q8_0-selfconv.gguf \
    --out results/layer_compare_0.5b_bf16_selfconv.csv
CUDA_VISIBLE_DEVICES="" python scripts/compare_layers.py --precision bf16 \
    --model Qwen/Qwen2.5-1.5B-Instruct --gguf models/qwen2.5-1.5b-instruct-q8_0-selfconv.gguf \
    --out results/layer_compare_1.5b_bf16_selfconv.csv      # run alone (memory)
# the official-file rows: the same with models/qwen2.5-*-instruct-q8_0.gguf and the
# CSVs results/layer_compare.csv, layer_compare_0.5b_bf16.csv, layer_compare_1.5b_bf16.csv
python scripts/layer_summary.py --out docs/figures/layer_drift.json \
    "0.5B, official Q8_0 GGUF, fp32 reference=results/layer_compare.csv" ...
python scripts/fill_docs.py
```
