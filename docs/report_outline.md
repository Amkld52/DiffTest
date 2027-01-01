# Report outline

Structure for the project report. This file holds no numbers: every number
in the report should be copied from a generated table (in `docs/results.md`
or the doc named), so that it can be traced to a file in `docs/figures/`.
Run `python scripts/reproduce.py --write` first so the tables are current.
Claims with their evidence, figures to use and the limitations:
`docs/report_support.md`.

## 1. Introduction
- Problem: the same model gives different outputs on different inference
  stacks and precisions; users cannot easily tell how much, or whether it
  matters.
- What DiffTest does: run one model through several setups, measure the
  difference against a reference, localise where it starts, recommend the
  fastest setup within user-given limits. It detects and explains; it does
  not fix engines.

## 2. Method
- Setups, engines and the reference (`docs/results.md`, Setups).
- Metrics: KL, top-1, token match, layer relative L2; bootstrap CIs and
  paired bootstrap (`docs/results.md`, What DiffTest measures).
- Controls that make the comparison fair:
  - same token ids, checked before metrics (`docs/token_compatibility.md`);
  - model files verified against their repositories (`docs/file_integrity.md`);
  - greedy decoding and stop-token rules (`docs/interface.md`,
    `docs/activations.md`);
  - noise floor: rerun, ONNX, threads (`docs/noise_floor.md`,
    `docs/thread_noise.md`).
- Prompt sets (`docs/results.md`, table `prompt_sets`).
- Speed method (`docs/benchmarking.md`).

## 3. Results
- Main correctness table (`main_results`) and every llama.cpp file type
  (`all_setups`).
- Categories (`categories_129`, `categories_varied`).
- Model comparisons (`pairwise_models`).
- Where text diverges (`divergence`) and what predicts it (`margin_auc`).
- Layers (figure `layer-gap.svg`, `docs/layers_1.5b.md`).
- Speed with spread, one session only (`speed_clean`, `speed_spread`,
  `speed_sessions`) and recommender picks (`recommender_clean`).
- Qwen with self-converted files and what changed (`qwen_findings`,
  `qwen_pairs`, `docs/gguf_provenance.md`).

## 4. Case studies
- Qwen's 16-bit gap: the official GGUF holds different weights
  (`docs/qwen_16bit_gap.md`, tables `qwen_gap_tests`, `gguf_weight_check`).
- What Q8_0 error relates to (`docs/q8_error_analysis.md`): descriptive
  only, no cause demonstrated.
- Tokenizer mismatches: Danube3 and SmolLM2 p041
  (`docs/token_compatibility.md`).

## 5. How much the data can show
- Prompt count and CI width (`prompt_count`, `docs/sample_size.md`).
- Smallest differences the prompts can detect (`detectable`,
  `detectable_setups`).

## 6. Limitations
- Copy the Limitations section of `docs/results.md`; do not add claims
  that are not in a table.

## 7. Reproducibility
- Pinned requirements, Docker image, CI jobs (`README.md`).
- One command for every table and figure: `python scripts/reproduce.py --write`;
  check mode: `python scripts/reproduce.py`.

## 8. Team split
- Person A: runners, scripts, tests, docs, Docker, CI.
- Person B: metrics, prompts, thresholds, bisection, minimisation, reports, CLI.
