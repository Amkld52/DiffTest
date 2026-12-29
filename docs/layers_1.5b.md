# Layer comparison on Qwen2.5-1.5B (llama.cpp Q8 vs Hugging Face)

How far llama.cpp Q8's hidden states are from Hugging Face's at every layer,
on the larger model. This is the same measurement as the 0.5B comparison
(NOTES.md, Task 5).

**Limits.** One machine, CPU only, the 21 category prompts (3-4 per
category), the last prompt token only. For 1.5B the Hugging Face side is
**bf16, not fp32** (see below).

## Why bf16, and is that good enough?

HF fp32 for 1.5B needs about 6 GB of RAM. This laptop has about 5 GB free,
and an earlier attempt crashed the session. bf16 peaks at 3.9 GB (measured).
A bf16 reference is itself slightly off fp32: about 1.6% mean relative L2
per layer on 0.5B (`noise_layers.py`). To see what that does to this
comparison, the 0.5B run was repeated with a bf16 reference:

| comparison (0.5B, layers 1-23) | mean relative L2 |
|---|---|
| llama.cpp Q8 vs HF fp32 | 0.077 |
| llama.cpp Q8 vs HF bf16 | 0.078 |

Switching the reference to bf16 moves the result by 0.001 (about 1%). Q8's
gap is about 5 times bf16's own error, and the two errors mostly point in
different directions, so they add up only a little. For this question, a
bf16 reference is good enough. It would not be good enough for comparing
setups that are themselves close to fp32.

## Results

Mean relative L2 difference over the hidden layers (key 1 up to the last
layer before the final norm), by prompt category:

| model (reference) | layers | english | code | numbers | hindi | arabic | chinese | all | largest at layer |
|---|---|---|---|---|---|---|---|---|---|
| 0.5B (fp32) | 1-23 | 0.083 | 0.071 | 0.071 | 0.101 | 0.075 | 0.063 | 0.077 | 12 |
| 0.5B (bf16) | 1-23 | 0.084 | 0.072 | 0.072 | 0.100 | 0.076 | 0.064 | 0.078 | 12 |
| 1.5B (bf16) | 1-27 | 0.077 | 0.064 | 0.082 | 0.100 | 0.067 | 0.061 | 0.075 | 5 |

- **Same size of gap.** Q8 moves the 1.5B model's hidden states by about
  7.5% per layer, the same as on 0.5B (7.7%). Cosine similarity stays at
  0.993-0.999 at every layer.
- **Hindi is again the furthest apart** (0.100 on both models), and it
  drifts early: on 1.5B it reaches 10-12% by layers 2-5, while the other
  categories stay at 6-8%. That matches the 0.5B notes. With 3 Hindi
  prompts, this is a consistent pattern across two models, not a measured
  rate.
- **Most of the gap appears in layer 1.** On 1.5B it goes from 0.5% after
  the embedding to 6-8% after layer 1. After that it stays between 4% and
  12% in every category. It does not build up steadily with depth, though
  English and numbers creep up from about 6% to 8-10% in the later layers.
- **Layer numbering lines up** (`check_layers.py`, 3 prompts, both models).
  For every llama.cpp layer *i*, the closest HF layer is *i*, never *i-1*
  or *i+1*. Both stacks report 29 entries for 1.5B and 25 for 0.5B.

**What this does not say.** On 10 earlier prompts (vs HF fp16, NOTES.md),
1.5B's Q8 output was closer to the reference than 0.5B's (mean KL 0.019 vs
0.045). The hidden-state gap is the same size on both, so the bigger model
may simply be less sensitive to it at the output. That is a guess from two
models and a few prompts; it was not tested here.

## Reproduce

```
CUDA_VISIBLE_DEVICES="" python scripts/compare_layers.py --precision bf16 \
    --model Qwen/Qwen2.5-1.5B-Instruct --gguf models/qwen2.5-1.5b-instruct-q8_0.gguf \
    --out results/layer_compare_1.5b_bf16.csv          # about 30 s
CUDA_VISIBLE_DEVICES="" python scripts/compare_layers.py --precision bf16 \
    --out results/layer_compare_0.5b_bf16.csv
python scripts/check_layers.py --precision bf16 \
    --model Qwen/Qwen2.5-1.5B-Instruct --gguf models/qwen2.5-1.5b-instruct-q8_0.gguf
python scripts/layer_summary.py results/layer_compare.csv \
    results/layer_compare_0.5b_bf16.csv results/layer_compare_1.5b_bf16.csv
```
