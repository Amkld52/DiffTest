# Two more model families: Pythia-410M and GPT-2 Medium

Families four and five, run with the same 129 prompts, setups, reference
(HF fp32 on CPU) and method as `docs/three_models.md`. Both have a different
architecture from the first three (GPT-NeoX and GPT-2, not Llama-style).

**Limits.** Small models, one laptop, CPU only. The Q8 GGUF files for these
two come from a widely used community quantiser (mradermacher), because
neither publisher releases GGUF files. They are not official files.

## Pythia-410M (EleutherAI)

- `EleutherAI/pythia-410m` (Apache-2.0), Hub commit `9879c9b`, 869 MB.
  GPT-NeoX architecture: attention and MLP run in parallel, with rotary
  positions on part of each head. 24 layers, vocabulary 50,304. It is a
  base model, not instruction-tuned.
- GGUF: `pythia-410m.Q8_0.gguf` from `mradermacher/pythia-410m-GGUF` (413 MB,
  SHA-256 `648402e5d816f…` in the run's `run.json`).
- Checked first: identical token ids on all 129 prompts, the same vocabulary
  and 25 activation entries on both stacks, and the same first generations.

Results vs HF fp32 (`results/EleutherAI--pythia-410m/correctness-extended.json`,
noise numbers from `noise_stats.csv` in the same folder):

| setup | mean KL [95% CI] | top-1 [95% CI] | token match [95% CI] | top token changed |
|---|---|---|---|---|
| llama.cpp Q8 | 0.0016 [0.0014, 0.0019] | 0.99 [0.98, 1.00] | 0.84 [0.79, 0.89] | 1 of 129 |
| HF bf16 | 0.0089 | 0.91 | – | 11 of 129 |
| ONNX fp32 | 1.5e-9 | 1.00 | 1.00 | 0 of 129 |

Speed (`benchmark.json`, `--runs 3`, tokens/s): llama.cpp Q8 35.4
(34.9-36.0), HF fp32 13.0 (13.0-13.0), ONNX fp32 8.3 (8.2-8.3).

- **Q8 is closest to fp32 on Pythia** of all models so far. Its mean KL is
  half of SmolLM2's (0.0032).
- **On Pythia, bf16 is further from fp32 than Q8 is**: about 5.5 times by
  KL, with 11 top-token changes against 1. On the other three models it was
  the other way round (Q8 6-17 times bf16). This data does not say why. One
  possible factor, untested: Pythia was trained in fp16, not bf16.
- **ONNX fp32's KL is larger than on the other models** (1.5e-9 vs about
  1e-11), but still far below anything else, with no token changes.
- **No category stands out** for Q8: means range from 0.0011 (Hindi) to
  0.0023 (English).

![Speed vs correctness, Pythia-410M](figures/pareto-pythia-410m-129prompts.svg)

## A model that could not be compared fairly: H2O Danube3-500M

`h2oai/h2o-danube3-500m-chat` (Apache-2.0) was the first choice for family
four. It was dropped from the comparison because the inputs would not have
been the same:
- **Different token ids for the same text.** The official HF tokenizer and
  the official GGUF (`h2oai/h2o-danube3-500m-chat-GGUF`, Q8_0) disagree on
  all 129 prompts. For example, "The" becomes token 1014 in HF and 415 in
  llama.cpp, and "hi" becomes 5365 and 12014. The GGUF adds a leading-space
  marker that the HF tokenizer does not.
- **The difference is visible in the output.** The first generation
  already differs ("Paris.\n\nNow, solve this" vs "Paris, which is the
  largest city in").

That is itself the kind of difference DiffTest is built to catch. It comes
from the tokenizer setup shipped with the model files, not from the
engines' arithmetic. Comparing the engines fairly would need llama.cpp to
take HF's token ids directly, which means a change to the runner interface.
It is left as an open item.

## A fix found on the way: GPT-2's position embeddings

GPT-2 adds a learned position vector to each token embedding. Hugging
Face's activation index 0 includes it, but llama.cpp's `embd` tensor comes
before it, so index 0 was 66% apart while every other index matched within
1%. The llama.cpp runner now takes index 0 from `inpL` (embeddings plus
positions) when a model has it; see `docs/activations.md`.
