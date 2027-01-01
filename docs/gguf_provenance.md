# Were the GGUF files made from the same weights as the HF models?

A llama.cpp-vs-HF comparison only measures the engine if both run the same
weights. This page checks every GGUF file used in DiffTest tensor by tensor,
and lists every result that used one of the official Qwen GGUF files, which
turned out to hold different weights (`docs/qwen_16bit_gap.md`).

All tables are filled by `scripts/fill_docs.py` from
`docs/figures/gguf_provenance_*.json` (`scripts/compare_gguf_tensors.py`),
`docs/figures/results_snapshot.json` and `docs/figures/layer_drift.json`
(`scripts/layer_summary.py --out`).

## Method

Each GGUF tensor is compared with a reference:

<!-- table: provenance_references -->
| model | reference kind | reference |
|---|---|---|
| Qwen2.5-0.5B | hf | Qwen2.5-0.5B-Instruct |
| Qwen2.5-1.5B | hf | Qwen2.5-1.5B-Instruct |
| SmolLM2-360M | gguf | smollm2-360m-f32.gguf |
| Granite-4.0-350M | gguf | granite-4.0-350m-f32.gguf |
| Pythia-410M | gguf | pythia-410m-f32.gguf |
| GPT-2-Medium | gguf | gpt2-medium-f32.gguf |
<!-- /table -->

- **Qwen (Qwen2 layout):** the HF safetensors directly. llama.cpp's
  converter only renames Qwen2 tensors, so they line up one to one.
- **The other four models:** llama.cpp reorders some tensors when converting
  (query/key rows for Llama-style models, fused attention for GPT-NeoX and
  GPT-2, transposed GPT-2 weights). The reference is the HF safetensors
  converted to **f32** by llama.cpp's own `convert_hf_to_gguf.py` (the
  version bundled with llama-cpp-python 0.3.37), which renames and reorders
  but does not round. On Qwen, where both are possible, the converter's
  F16 output equals the HF weights bit for bit after rounding to F16
  (`docs/qwen_16bit_gap.md`).
- **Unquantized tensors** (F32, F16, BF16) must equal the reference after
  rounding it to the file's own type.
- **Q8_0 tensors:** the reference is quantized to Q8_0 by `gguf-py` and the
  32-value blocks are compared byte by byte, once directly and once after
  rounding the reference to F16 first (some files are quantized from a F16
  file). Same weights give identical blocks one way or the other.
- **Other quantized tensors** (k-quants, Q5_0, Q5_1) cannot be re-created
  exactly here; their size of difference from the reference is shown. For
  them the verdict rests on the unquantized and Q8_0 tensors of the same
  file.

Conversion notes:
- The converter was run with its own pinned `transformers` 4.57.6 and
  `sentencepiece`, installed into a separate folder (not the project
  environment). With the project's newer `transformers`, Pythia's conversion
  fails on a renamed config key; Qwen's, SmolLM2's and Granite's output files
  were byte-identical with either version.
- GPT-2: the bundled converter fails on GPT-2's attention-mask buffers
  (`h.N.attn.bias`), which are not weights; its own comment says they are not
  needed, but the code still tries to convert them. A copy of the converter
  with that one line removed (skip the buffers) was used for GPT-2 only; no
  weight is treated differently.
- A head tied to the embeddings is stored once by the converter; files that
  store it separately (`output.weight`) are compared with the embeddings.

## Result: every file

<!-- table: gguf_provenance -->
| model | GGUF file | tensors compared | unquantized tensors equal to reference (after rounding to the file's type) | Q8_0: smallest share of identical blocks | other quantized: largest relative L2 | verdict |
|---|---|---|---|---|---|---|
| Qwen2.5-0.5B | qwen2.5-0.5b-instruct-q8_0.gguf | 291 | 73 of 121 | 0 (170 tensors) | – | DIFFERENT weights |
| Qwen2.5-0.5B | qwen2.5-0.5b-instruct-fp16.gguf | 291 | 75 of 291 | – | – | DIFFERENT weights |
| Qwen2.5-0.5B | qwen2.5-0.5b-instruct-q6_k.gguf | 291 | 73 of 121 | 0 (146 tensors) | 0.784 (24 tensors) | DIFFERENT weights |
| Qwen2.5-0.5B | qwen2.5-0.5b-instruct-q5_k_m.gguf | 291 | 73 of 121 | 0 (13 tensors) | 6.15 (157 tensors) | DIFFERENT weights |
| Qwen2.5-0.5B | qwen2.5-0.5b-instruct-q4_k_m.gguf | 291 | 73 of 121 | 0 (13 tensors) | 6.15 (157 tensors) | DIFFERENT weights |
| Qwen2.5-0.5B | qwen2.5-0.5b-instruct-f16-selfconv.gguf | 290 | 290 of 290 | – | – | same weights |
| Qwen2.5-0.5B | qwen2.5-0.5b-instruct-q8_0-selfconv.gguf | 290 | 121 of 121 | 1 (169 tensors) | – | same weights |
| Qwen2.5-0.5B | qwen2.5-0.5b-instruct-q6_k-selfconv.gguf | 290 | 121 of 121 | 1 (145 tensors) | 0.0193 (24 tensors) | same weights |
| Qwen2.5-0.5B | qwen2.5-0.5b-instruct-q5_k_m-selfconv.gguf | 290 | 121 of 121 | 1 (13 tensors) | 0.0502 (156 tensors) | same weights |
| Qwen2.5-0.5B | qwen2.5-0.5b-instruct-q4_k_m-selfconv.gguf | 290 | 121 of 121 | 1 (13 tensors) | 0.076 (156 tensors) | same weights |
| Qwen2.5-1.5B | qwen2.5-1.5b-instruct-q8_0.gguf | 339 | 85 of 141 | 0 (198 tensors) | – | DIFFERENT weights |
| Qwen2.5-1.5B | qwen2.5-1.5b-instruct-f16-selfconv.gguf | 338 | 338 of 338 | – | – | same weights |
| Qwen2.5-1.5B | qwen2.5-1.5b-instruct-q8_0-selfconv.gguf | 338 | 141 of 141 | 1 (197 tensors) | – | same weights |
| SmolLM2-360M | smollm2-360m-instruct-q8_0.gguf | 290 | 65 of 65 | 1 (225 tensors) | – | same weights |
| SmolLM2-360M | SmolLM2-360M-Instruct-f16.gguf | 290 | 290 of 290 | – | – | same weights |
| SmolLM2-360M | SmolLM2-360M-Instruct-Q6_K.gguf | 290 | 65 of 65 | 1 (193 tensors) | 0.0225 (32 tensors) | same weights |
| SmolLM2-360M | SmolLM2-360M-Instruct-Q5_K_M.gguf | 290 | 65 of 65 | 1 (17 tensors) | 0.0481 (208 tensors) | same weights |
| SmolLM2-360M | SmolLM2-360M-Instruct-Q4_K_M.gguf | 290 | 65 of 65 | 1 (17 tensors) | 0.0837 (208 tensors) | same weights |
| Granite-4.0-350M | granite-4.0-350m-Q8_0.gguf | 254 | 57 of 57 | 1 (197 tensors) | – | same weights |
| Granite-4.0-350M | granite-4.0-350m-bf16.gguf | 254 | 254 of 254 | – | – | same weights |
| Granite-4.0-350M | granite-4.0-350m-Q6_K.gguf | 254 | 57 of 57 | – | 0.0211 (197 tensors) | same weights |
| Granite-4.0-350M | granite-4.0-350m-Q5_K_M.gguf | 254 | 57 of 57 | – | 0.0416 (197 tensors) | same weights |
| Granite-4.0-350M | granite-4.0-350m-Q4_K_M.gguf | 254 | 57 of 57 | – | 0.0822 (197 tensors) | same weights |
| Pythia-410M | pythia-410m.Q8_0.gguf | 292 | 194 of 194 | 1 (98 tensors) | – | same weights |
| Pythia-410M | pythia-410m.f16.gguf | 292 | 292 of 292 | – | – | same weights |
| Pythia-410M | pythia-410m.Q6_K.gguf | 292 | 194 of 194 | – | 0.0189 (98 tensors) | same weights |
| Pythia-410M | pythia-410m.Q5_K_M.gguf | 292 | 194 of 194 | – | 0.0379 (98 tensors) | same weights |
| Pythia-410M | pythia-410m.Q4_K_M.gguf | 292 | 194 of 194 | – | 0.0747 (98 tensors) | same weights |
| GPT-2-Medium | gpt2-medium.Q8_0.gguf | 293 | 195 of 195 | 1 (98 tensors) | – | same weights |
| GPT-2-Medium | gpt2-medium.f16.gguf | 293 | 293 of 293 | – | – | same weights |
| GPT-2-Medium | gpt2-medium.Q6_K.gguf | 293 | 195 of 195 | – | 0.0207 (98 tensors) | same weights |
| GPT-2-Medium | gpt2-medium.Q5_K_M.gguf | 293 | 195 of 195 | – | 0.0385 (98 tensors) | same weights |
| GPT-2-Medium | gpt2-medium.Q4_K_M.gguf | 293 | 195 of 195 | – | 0.076 (98 tensors) | same weights |
<!-- /table -->

- **All official Qwen files differ from the HF weights**, for both
  Qwen2.5-0.5B and Qwen2.5-1.5B. The files converted here from the HF
  weights ("selfconv") match them.
- **Every file of SmolLM2, Granite, Pythia and GPT-2 holds the HF weights**,
  official or community-made. Some were quantized from a F16 intermediate
  (they match only via F16); that is the same weights.
- So results for those four models compare engines and precisions, as
  intended.

## Qwen2.5-0.5B with files made from the HF weights

The same metrics on the same prompts, official GGUF next to the file made
here from the HF weights (converted, then quantized with llama.cpp's own
quantizer, `scripts/quantize_gguf.py`, default recipe of each type):

<!-- table: qwen_official_vs_selfconv -->
| file type | prompt set (prompts) | mean KL, official GGUF (different weights) | mean KL, self-converted | top-1, official GGUF | top-1, self-converted |
|---|---|---|---|---|---|
| F16 | extended (129) | 0.0264 [0.0217, 0.0317] | 5.65e-06 [4.21e-06, 7.41e-06] | 0.91 [0.86, 0.96] | 0.99 [0.98, 1] |
| Q8_0 | extended (129) | 0.0298 [0.0244, 0.0357] | 0.00407 [0.00339, 0.00487] | 0.9 [0.84, 0.95] | 0.97 [0.94, 0.99] |
| Q8_0 | varied (105) | 0.0335 [0.0252, 0.0429] | 0.00415 [0.0033, 0.00508] | 0.88 [0.81, 0.93] | 0.97 [0.93, 1] |
| Q6_K | extended (129) | 0.03 [0.0246, 0.0365] | 0.0156 [0.0133, 0.0182] | 0.91 [0.85, 0.95] | 0.94 [0.89, 0.98] |
| Q5_K_M | extended (129) | 0.0612 [0.0508, 0.0726] | 0.0507 [0.0402, 0.0625] | 0.85 [0.79, 0.91] | 0.89 [0.84, 0.95] |
| Q4_K_M | extended (129) | 0.0969 [0.072, 0.134] | 0.0666 [0.0571, 0.077] | 0.81 [0.74, 0.88] | 0.89 [0.84, 0.95] |
<!-- /table -->

The official files are labelled "different weights" wherever they appear.
The self-converted files are what an engine comparison for Qwen should use.

## Layer drift, including Qwen2.5-1.5B

Mean relative L2 of llama.cpp Q8_0's hidden states from HF's, over the
hidden layers (21 category prompts, last prompt token):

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

With the HF weights, Qwen's Q8_0 layer drift is much smaller than the
official files suggested, on both model sizes. For 1.5B the reference is HF
bf16 (fp32 does not fit in this laptop's memory, `docs/layers_1.5b.md`). On
0.5B the bf16 reference is now no longer a small correction: compare the two
self-converted 0.5B rows. So the 1.5B self-converted figure contains bf16's
own error as well as Q8_0's.

## Every result that used an official Qwen GGUF

"Different weights": an official Qwen GGUF compared with HF, so the number
measures the weight difference plus the engine. "Publisher's weights": two
official files compared with each other, so it measures quantisation of the
publisher's weights, not of the HF model. "Not affected": no official Qwen
GGUF compared with HF.

| result | where | compares | what was done |
|---|---|---|---|
| Qwen llama.cpp F16, Q8_0, Q6_K, Q5_K_M, Q4_K_M vs HF fp32 (extended set) | `docs/results.md` (main results, every file type), README | different weights | main results table now uses the self-converted Q8_0; the every-file-type table shows official (labelled) and self-converted rows |
| Qwen llama.cpp Q8_0 vs HF on the varied set and per category | `docs/results.md` (categories) | different weights | re-run with the self-converted Q8_0 (`results_figures.py`); the official file's numbers kept in `results_summary.json` (`varied_official`, official setup) |
| Model comparisons, divergence, margin AUC, top prompts, Q8_0 vs noise floor | `docs/results.md` (deeper analysis), `analysis.json` | different weights for every Qwen entry | re-run with the self-converted Q8_0 (`deep_analysis.py`); the official file's results kept under `qwen_official` and compared in `docs/results.md`, "What changed for Qwen" |
| Layer-gap figure, Qwen line | `docs/results.md`, `layer-gap.svg` | different weights | redrawn with the self-converted Q8_0; the official line kept in `results_summary.json` |
| Qwen2.5-1.5B layer drift | `docs/layers_1.5b.md` | different weights | re-run with a 1.5B Q8_0 made from the HF weights (table above) |
| Q8_0 error analysis, Qwen KL columns | `docs/q8_error_analysis.md` | different weights | re-run with the self-converted Q8_0 and F16 (`q8_error_analysis.py`); official KLs kept as `*_official`; changed conclusions listed on the page |
| Prompt count and interval width, Qwen row | `docs/sample_size.md`, `docs/prompt_count.md` | different weights | re-run with the self-converted Q8_0 (`sample_size.py`); the official file's results kept under `qwen_official`; changed conclusions listed in `docs/prompt_count.md` |
| Neighbouring file types (e.g. Q8_0 minus F16), Qwen | `docs/sample_size.md` | publisher's weights | labelled; the same pairs for the self-converted files added |
| GPU set, llama.cpp Q8_0 row (21 prompts) | `docs/results.md`, README | different weights | labelled |
| Pareto chart and recommender, Qwen | `docs/figures/pareto-qwen2.5-0.5b-*`, `recommender_eval*.json`, `docs/recommender_eval.md` | different weights | rebuilt from the clean speed benchmark with the self-converted setups (`pareto-<model>-clean.*`, `recommender_eval_clean.json`); the recommender now leaves official Qwen setups out by default (`recommend.py --include-different-weights` puts them back); official setups take no part in the front in every chart and table (hollow grey points labelled "different weights"); older charts and `recommender_eval.json` / `recommender_eval_variants.json` kept as records, not re-run |
| Older write-ups quoting Qwen llama.cpp numbers | `docs/three_models.md`, `docs/second_model.md`, `docs/more_models.md`, `docs/recommender_eval.md`, `docs/sample_size.md` | different weights | notice at the top of each page, kept as records; `three_models.md`'s two figures are rebuilt and now show the self-converted Q8_0 (said in its notice) |
| Speed of the official files | `docs/benchmarking.md` | not affected (speed depends on the tensor types in the file, not on the weight values) | none; note that the official "Q6_K" file is mostly Q8_0 inside (`gguf_tensor_types.json`) |
| Thread and batch noise; rerun determinism; position-embedding recheck | `docs/thread_noise.md`, `docs/noise_floor.md`, `docs/llamacpp_position_embeddings.md` | not affected (llama.cpp compared with itself on the same file) | none |
| Q8_0-to-bf16 ratio given "for scale" | `docs/noise_floor.md` | different weights | labelled in the sentence (consistency audit) |
| GPU run script, Qwen llama.cpp Q8_0 on CUDA | `scripts/gpu_run.py`, `docs/gpu_run.md` | different weights (never run) | `docs/gpu_run.md` says to label it and keep it out of fronts and picks |
| Token checks | `docs/token_compatibility.md` | not affected (tokenizer only; it matches HF) | none |
| ONNX Runtime and HF bf16 results | everywhere | not affected (no GGUF) | none |

## Limits

One conversion per model, with the converter version bundled with the
engine used here. k-quant tensors are checked only by size of difference.
The verdict says whether the weights are the same, not how or why the
official Qwen files were made differently.

## Reproduce

```bash
# converter: vendor/llama.cpp from the llama-cpp-python 0.3.37 sdist;
# DIR holds transformers==4.57.6 and sentencepiece (pip install --target DIR ...)
PYTHONPATH=vendor/llama.cpp/gguf-py:DIR python vendor/llama.cpp/convert_hf_to_gguf.py \
    <HF snapshot> --outtype f32 --outfile refs/<model>-f32.gguf
python scripts/compare_gguf_tensors.py --reference gguf:refs/<model>-f32.gguf \
    --gguf models/<model files> --out docs/figures/gguf_provenance_<model>.json
python scripts/compare_gguf_tensors.py --reference hf:Qwen/Qwen2.5-0.5B-Instruct \
    --gguf models/qwen2.5-0.5b-instruct-*.gguf --out docs/figures/gguf_provenance_qwen2.5-0.5b.json
python scripts/quantize_gguf.py models/qwen2.5-0.5b-instruct-f16-selfconv.gguf \
    models/qwen2.5-0.5b-instruct-q8_0-selfconv.gguf q8_0      # and q6_k, q5_k_m, q4_k_m
python scripts/compare_layers.py --gguf models/qwen2.5-0.5b-instruct-q8_0-selfconv.gguf \
    --out results/layer_compare_selfconv.csv                  # and the bf16 / 1.5B runs
python scripts/layer_summary.py --out docs/figures/layer_drift.json LABEL=CSV ...
python scripts/fill_docs.py
```
