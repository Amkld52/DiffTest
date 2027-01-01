# Report support material

Working material for writing the project report: an outline, the claims
with their evidence, the figures and tables to use, and the limitations.
This is not report text. Every number here is in a generated table, filled
by `scripts/fill_docs.py` from the committed result files; copy numbers into
the report only from a generated table, after running
`python scripts/reproduce.py` to check that the tables are current.

## (a) Proposed outline

1. **Introduction.** One model can give different outputs on different
   engines and precisions; DiffTest measures how much and where, and does
   not fix engines.
2. **Setups and models.** Three engines (HF, llama.cpp, ONNX Runtime), the
   precisions run, five small models from five families, HF fp32 on CPU as
   the reference.
3. **Method.** KL, top-1, token match, layer relative L2; bootstrap and
   paired-bootstrap intervals over prompts; token ids checked before any
   metric; every model file checked against its published hash.
4. **Fair-comparison checks.** Tokenizer check (Danube3 and one SmolLM2
   prompt excluded), GGUF provenance (official Qwen files hold different
   weights, so Qwen uses files made from the HF weights).
5. **Noise floor.** What "no real difference" looks like: rerun, second
   fp32 engine, threads.
6. **Correctness results.** Main table, every llama.cpp file type, the GPU
   setups on 21 prompts.
7. **Where and why outputs change.** Categories, where text diverges, what
   predicts a changed top token, layers; all descriptive.
8. **How much the prompt sets can show.** Interval widths by prompt count,
   smallest detectable differences, ranking not stable across sets.
9. **Speed and the recommender.** One clean session, run-to-run spread,
   sessions not comparable, Pareto fronts, recommender picks and ties.
10. **Limitations and exclusions.** Section (d) below.
11. **Reproducibility.** Pinned versions, Docker image, CI, one command
    rebuilds and checks every table and figure.
12. **Team split.** Person A: runners, scripts, tests, CI, Docker. Person B:
    metrics, prompts, thresholds, bisection, minimisation, reports, CLI.

## (b) Headline claims and their evidence

Every row is computed by `scripts/fill_docs.py` (`report_claims`) from the
result file named in it. "Sample" is the number of prompts, files or runs
behind the number. Rows resting on fewer than 10 changed prompts say that
their interval is likely too narrow.

<!-- table: report_claims -->
| claim | number | sample | 95% interval | result file | script |
|---|---|---|---|---|---|
| ONNX Runtime fp32 matches HF fp32 to rounding on all five models (largest of the five) | Pythia-410M: mean KL 1.49e-09 | 129 prompts per model | [1.23e-09, 1.79e-09] | `docs/figures/results_summary.json` | `scripts/results_figures.py` |
| llama.cpp Q8_0's error depends on the model (smallest of the five) | Pythia-410M: mean KL 0.00162 | 129 prompts | [0.00141, 0.00186] | `docs/figures/results_summary.json` | `scripts/results_figures.py` |
| llama.cpp Q8_0's error depends on the model (largest of the five) | GPT-2-Medium: mean KL 0.0253 | 129 prompts | [0.0222, 0.0285] | `docs/figures/results_summary.json` | `scripts/results_figures.py` |
| bf16 is not always closer to fp32 than Q8_0: on Pythia it is further | bf16 0.0089 vs Q8_0 0.00162 | 129 prompts | bf16 [0.00729, 0.0109], Q8_0 [0.00141, 0.00186] | `docs/figures/results_summary.json` | `scripts/results_figures.py` |
| Every official Qwen2.5-0.5B GGUF holds different weights from the HF model | 5 of 5 files differ | 49 norm tensors per file | none (exact comparison) | `docs/figures/gguf_weight_check.json` | `scripts/check_gguf_weights.py` |
| Qwen Q8_0, official file (different weights) | mean KL 0.0298 | 129 prompts | [0.0244, 0.0357] | `docs/figures/results_snapshot.json` | `scripts/snapshot_results.py` |
| Qwen Q8_0, made here from the HF weights | mean KL 0.00407 | 129 prompts | [0.00339, 0.00487] | `docs/figures/results_snapshot.json` | `scripts/snapshot_results.py` |
| Qwen F16 made here from the HF weights: llama.cpp itself is close to HF | mean KL 5.65e-06 | 129 prompts | [4.21e-06, 7.41e-06] | `docs/figures/results_snapshot.json` | `scripts/snapshot_results.py` |
| The reference's own margin predicts a changed top token (Qwen) | AUC 0.98 | 4 changed of 129 prompts (interval likely too narrow) | [0.95, 1] | `docs/figures/analysis.json` | `scripts/deep_analysis.py` |
| The reference's own margin predicts a changed top token (GPT-2) | AUC 0.86 | 27 changed of 129 prompts | [0.8, 0.92] | `docs/figures/analysis.json` | `scripts/deep_analysis.py` |
| The mean layer gap does not predict it (Qwen) | AUC 0.34 | 4 changed of 129 prompts (interval likely too narrow) | [0.11, 0.5] | `docs/figures/analysis.json` | `scripts/deep_analysis.py` |
| The mean layer gap does not predict it (GPT-2) | AUC 0.41 | 27 changed of 129 prompts | [0.29, 0.53] | `docs/figures/analysis.json` | `scripts/deep_analysis.py` |
| These two models' Q8_0 errors cannot be put in order (Qwen2.5-0.5B - SmolLM2-360M, self-converted Qwen) | paired difference 0.000879 | 129 prompts | [-7.74e-05, 0.00183] (includes 0) | `docs/figures/analysis.json` | `scripts/deep_analysis.py` |
| These two models' Q8_0 errors cannot be put in order (Qwen2.5-0.5B - Granite-4.0-350M, self-converted Qwen) | paired difference -0.00148 | 129 prompts | [-0.00379, 0.000271] (includes 0) | `docs/figures/analysis.json` | `scripts/deep_analysis.py` |
| The model ranking by Q8_0 mean KL is not stable across the two prompt sets | same order: no | 129 and 105 prompts | none (ranking of means) | `docs/figures/results_summary.json` | `scripts/results_figures.py` |
| HF int4 has the largest difference from fp32 of every setup (GPU, Qwen only) | mean KL 0.343 | 21 prompts | [0.234, 0.463] | `docs/figures/results_snapshot.json` | `scripts/snapshot_results.py` |
| Speeds are only comparable within one session: an earlier session's median often lies outside this session's range | 17 of 31 setups | 5 runs per setup | none (slowest-to-fastest range per setup) | `docs/figures/speed_clean.json` | `scripts/summarise_clean_speed.py` |
| Every recommender pick agrees with the answer worked out from the raw numbers | agree: yes | 30 picks (5 models x 6 limits) | none (exact check) | `docs/figures/recommender_eval_clean.json` | `scripts/recommend_eval.py` |
| Danube3 is left out: its HF and GGUF tokenizers give different token ids | 234 of 234 prompts differ | 234 prompts | none (exact comparison) | `docs/figures/token_check.json` | `scripts/check_tokens_all.py` |
| SmolLM2's GGUF tokenizer differs from HF on one prompt, which is left out | 1 of 234 prompts differ | 234 prompts | none (exact comparison) | `docs/figures/token_check.json` | `scripts/check_tokens_all.py` |
| HF fp32 rerun in a new process is bit-identical (relative L2 of every layer, and KL) | largest difference 0 | 129 prompts per model | none (exact comparison) | `docs/figures/noise_stats.csv` | `scripts/noise_stats.py` |
<!-- /table -->

## (c) Figures and tables to include

Figures (all in `docs/figures/`, rebuilt by `scripts/reproduce.py --write`):

| figure | shows | section |
|---|---|---|
| `kl-by-setup.svg` | mean KL vs HF fp32 per setup, five models, log scale | 6 |
| `q8-kl-by-category.svg` | llama.cpp Q8_0 mean KL per category, extended set | 7 |
| `q8-kl-varied-by-category.svg` | the same on the varied set | 7 |
| `margin-vs-change.svg` | reference margin of each prompt, changed top tokens marked | 7 |
| `layer-gap.svg` | relative L2 from HF fp32 at every layer, three setups | 7 |
| `sample-size.svg` | interval width against the number of prompts | 8 |
| `pareto-<model>-clean.svg` (five files) | speed against correctness, clean session; official Qwen files drawn hollow and left out of the front | 9 |
| `q8-error-analysis.svg` | weight and activation statistics against Q8_0 KL (descriptive, five points) | 7 or appendix |

Leave out the older `pareto-<model>-129prompts.svg` and
`pareto-<model>-variants.svg` charts: their speeds come from earlier
sessions, and the clean charts replace them.

Tables (generated; name as in `<!-- table: NAME -->` and the doc holding it):

| table | doc | section |
|---|---|---|
| `prompt_sets` | `docs/results.md` | 3 |
| `token_check_summary` | `docs/token_compatibility.md` | 4 |
| `gguf_weight_check` | `docs/qwen_16bit_gap.md` | 4 |
| `qwen_official_vs_selfconv` | `docs/gguf_provenance.md` | 4 |
| `noise_floor`, `thread_noise` | `docs/results.md` | 5 |
| `main_results`, `all_setups`, `gpu_21` | `docs/results.md` | 6 |
| `categories_129`, `categories_varied`, `model_order` | `docs/results.md` | 7, 8 |
| `pairwise_models`, `divergence`, `margin_auc`, `layer_gap` | `docs/results.md` | 7 |
| `qwen_findings`, `qwen_pairs` | `docs/results.md` | 4, 7 |
| `prompt_count`, `detectable_setups`, `detectable` | `docs/results.md`, `docs/sample_size.md` | 8 |
| `speed_clean`, `speed_spread`, `speed_sessions` | `docs/results.md` | 9 |
| `recommender_clean` | `docs/results.md` | 9 |
| `report_claims` (above) | this page | summary or appendix |

## (d) Limitations and exclusions

Each point with where its evidence is. Numbers: the claims table above or
the doc named.

- **Danube3 excluded.** H2O Danube3-500M's HF tokenizer and official GGUF
  give different token ids on every prompt, so the engines would not see
  the same input (claims table; `docs/token_compatibility.md`).
- **One SmolLM2 prompt excluded.** Varied prompt p041: SmolLM2's GGUF
  tokenizes "\n\n" as one token where HF uses two. Left out of SmolLM2's
  varied results; SmolLM2's other GGUF file types were not run for this
  reason (`docs/results.md`, Limitations).
- **Different-weights Qwen files.** Every official Qwen GGUF holds weights
  that differ from the HF model, so official-file results measure the
  weight difference plus the engine. They are labelled, kept out of Pareto
  fronts and recommender picks, and Qwen's engine results use files made
  here from the HF weights. How and why the published weights differ is not
  known (`docs/gguf_provenance.md`, `docs/qwen_16bit_gap.md`).
- **Speed noise under WSL.** One laptop under WSL2. Speeds move between
  sessions by more than a setup's own run-to-run range, the cause is not
  known (the Windows host's state cannot be seen from WSL), and llama.cpp's
  runs are spread widely even within a session. Speeds are compared only
  within one session, by their ranges (`docs/results.md`, Speed;
  `docs/benchmarking.md`).
- **Few changed prompts.** The claims about what predicts a changed top
  token rest on few events for Qwen, Granite, SmolLM2 and Pythia (fewer
  than 10), so those intervals are likely too narrow (claims table;
  `docs/results.md`, Deeper analysis).
- **Ranking not stable across prompt sets.** The order of the models by
  Q8_0 error differs between the 129- and 105-prompt sets, and some pairs
  cannot be ordered at all (claims table).
- **One machine, CPU only.** All extended and varied results come from one
  laptop's CPU. GPU numbers exist only for Qwen on 21 prompts; the GPU
  script for the other models has never run on a GPU (`docs/gpu_run.md`).
- **Small models, short prompts.** Five small models (Qwen2.5-0.5B,
  SmolLM2-360M, Granite-4.0-350M, Pythia-410M, GPT-2 Medium; plus one
  Qwen2.5-1.5B layer check with a bf16 reference), short hand-written
  prompts, 16 greedy tokens, hidden states at the last prompt token only.
- **Intervals cover prompts only.** They say nothing about other models,
  machines or kinds of prompt, and with many comparisons an occasional
  non-overlap can be chance.
- **Older records not re-run.** `recommender_eval.json`,
  `recommender_eval_variants.json` and the older Pareto charts reflect older
  code and speeds; use the clean versions.
