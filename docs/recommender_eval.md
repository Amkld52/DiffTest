# Recommender evaluation and stress tests

> **Qwen note (added later).** Every Qwen llama.cpp number on this page comes
> from the official Qwen GGUF files, which hold different weights from the HF
> model they are compared with. Those numbers measure the weight difference
> plus the engine, not the engine alone. Files made from the HF weights, and
> what changes with them: `docs/gguf_provenance.md`.
>
> **Not re-run (added later).** `docs/figures/recommender_eval.json`, which
> this page quotes, and `docs/figures/recommender_eval_variants.json` were
> not re-run after two later changes to the recommender: it now
> reports a tie instead of one pick when speed ranges overlap, and it leaves
> out official Qwen GGUF files (different weights) by default. Their picks
> are a record of the older code and older speeds. Current picks, from the
> clean speed benchmark: `docs/figures/recommender_eval_clean.json`
> (`docs/results.md`, "The recommender").

The recommender (`scripts/recommend.py`, `difftest recommend`) names the
fastest setup whose correctness is inside limits the user gives. This page
checks it against the raw results and with awkward inputs. It does not choose
limits: every limit below is an example.

## 1. Picks checked against the raw results

Source: `docs/figures/recommender_eval.json` (`scripts/recommend_eval.py`),
using each model's `benchmark.json` and `correctness-extended.json` (129
prompts).

For six example limit pairs, the recommender's pick is compared with an
independent answer worked out directly from the raw numbers. That answer is
the fastest setup with both a speed and a correctness result, inside both
limits. The reference counts as KL 0 and top-1 1.

| limits (max mean KL, min top-1) | Qwen2.5-0.5B | SmolLM2-360M | Granite-4.0-350M | Pythia-410M | GPT-2-Medium |
|---|---|---|---|---|---|
| 0, 1.0 | HF fp32 | HF fp32 | HF fp32 | HF fp32 | HF fp32 |
| 0.001, 0.95 | HF fp32 | HF fp32 | HF fp32 | HF fp32 | HF fp32 |
| 0.005, 0.90 | HF fp32 | llama.cpp Q8 | HF fp32 | llama.cpp Q8 | HF fp32 |
| 0.01, 0.90 | HF fp32 | llama.cpp Q8 | llama.cpp Q8 | llama.cpp Q8 | HF fp32 |
| 0.03, 0.85 | llama.cpp Q8 | llama.cpp Q8 | llama.cpp Q8 | llama.cpp Q8 | HF fp32 |
| no limit | llama.cpp Q8 | llama.cpp Q8 | llama.cpp Q8 | llama.cpp Q8 | llama.cpp Q8 |

**All 30 picks agree with the independent answer.**
- **ONNX fp32 is never picked.** It is always as correct as the reference
  but slower on these models.
- **GPT-2 keeps HF fp32 at 0.03 / 0.85**, because its Q8 top-1 is 0.79.
- **The GPU rows in Qwen's `benchmark.json` (earlier session) are listed as
  "no correctness result"**, since they were not run on the 129 prompts. They
  are never recommended.

## 2. Leave one model out

Would limits taken from *other* models accept this model's llama.cpp Q8?
Each model in turn is held out. The limits come from the other four models'
Q8 results, by two rules: their median, and their strictest value.

| held out | its Q8: KL, top-1 | median of others: limits → Q8 | strictest of others: limits → Q8 |
|---|---|---|---|
| Qwen2.5-0.5B | 0.0298, 0.90 | ≤ 0.0044, ≥ 0.95 → **fails** | ≤ 0.0016, ≥ 0.99 → fails |
| SmolLM2-360M | 0.0032, 0.94 | ≤ 0.0154, ≥ 0.93 → passes | ≤ 0.0016, ≥ 0.99 → fails |
| Granite-4.0-350M | 0.0055, 0.96 | ≤ 0.0142, ≥ 0.92 → passes | ≤ 0.0016, ≥ 0.99 → fails |
| Pythia-410M | 0.0016, 0.99 | ≤ 0.0154, ≥ 0.92 → passes | ≤ 0.0032, ≥ 0.96 → passes |
| GPT-2-Medium | 0.0253, 0.79 | ≤ 0.0044, ≥ 0.95 → **fails** | ≤ 0.0016, ≥ 0.99 → fails |

Limits learned from typical models (the median rule) accept Q8 for the three
low-error models but reject it for Qwen and GPT-2. So a limit tuned on some
models gives a different answer on a new one. Measuring the new model is
necessary, which matches the model-to-model differences in `docs/results.md`.

## 3. Stress tests (`tests/test_recommend.py`)

| case | behaviour |
|---|---|
| limit exactly at the measured value | passes (limits are inclusive); one float step stricter fails |
| top-1 116/129 = 0.899 against 0.9 | fails, and the reason prints `0.899 < 0.9` (3 decimals) |
| infinitely loose limits | everything passes; the fastest wins |
| impossible limits (KL ≤ -1, top-1 ≥ 1.5) | nothing passes, not even the reference; every setup says why |
| no benchmark rows | nothing recommended; every setup: "no benchmark result" |
| no correctness rows | only the reference (correct by definition) can pass; the others: "no correctness result" |
| NaN in the correctness results | never passes |
| a setup benchmarked but never checked | listed as failed: "no correctness result" |

### Bugs found and fixed here

- **Crash with mixed speed rows.** When the fastest setup had a speed range
  (several runs) but another passing setup had one run only, the tie check
  failed with `KeyError: 'tokens_per_s_max'`. A one-run row now counts its
  single speed as its maximum.
- **Duplicate rows were silently overwritten.** A setup listed twice in
  `benchmark.json` or the correctness file kept only its last row. In the
  test, a 20 tokens/s result was replaced by 5. Duplicates are now refused
  with a clear error.
- **NaN limits.** A NaN limit made every setup fail, the reference included,
  with reasons like "mean KL 0 > nan". It is now refused as invalid input.
- **Unclear reason text** (fixed earlier). KL is now shown with 3
  significant figures, so a KL of 4e-17 against a limit of 0 no longer
  prints as "0.0000 > 0.0".

Earlier fixes (NaN results passing every limit, unchecked setups vanishing)
are in NOTES.md, "Recommender: known-answer tests and two fixes".
