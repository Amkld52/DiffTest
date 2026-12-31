# Reproducing the published results

One command rebuilds every table and figure behind `docs/results.md` and
checks them against the committed copies.

```bash
python scripts/reproduce.py           # full check (or: difftest reproduce)
python scripts/reproduce.py --fast    # tiny test models only, ~1 minute
python scripts/reproduce.py --write   # rebuild and overwrite docs/figures/
                                      # (lists what changed; exits 1 if anything did)
```

## Full mode

1. **Rebuild** into a temporary folder from the saved runs in `results/`.
   No model is loaded:
   - `results_figures.py`: `results_summary.json`, `kl-by-setup.svg`,
     `q8-kl-by-category.svg`, `q8-kl-varied-by-category.svg`, `layer-gap.svg`
   - `deep_analysis.py`: `analysis.json`, `margin-vs-change.svg`
   - `sample_size.py`: `sample_size.json`, `sample-size.svg`
2. **Compare** every number in the three JSON files with
   `docs/figures/`, to a relative tolerance of 1e-9, and every SVG byte for
   byte.
3. **Report.** It prints "everything matches" and exits 0, or lists each
   mismatch (e.g. `results_summary.json: [0].setups.llama.cpp q8
   cpu.mean_kl: 0.03, committed 0.0298`) and exits 1.

The saved runs are not in git (about 90 MB per setup and model). To create
them, follow "Reproduce" in `docs/results.md`; this takes a few hours on a
laptop CPU. Once they exist, a full check takes a few minutes.

`docs/figures/noise_stats.csv` is not rebuilt here, because it combines the
per-model files written by `noise_stats.py`.

## Fast mode

For checking an installation without the large models. It runs the tiny
Hugging Face test model (5 MB, pinned commit) as:
- HF fp32 (the reference) and a second HF fp32 run;
- HF bf16;
- ONNX Runtime fp32;
- the tiny llama.cpp model, run twice.

Each run uses four prompts. The scores (mean/max KL, top-1, token match) are
compared with `tests/data/reproduce_fast.json`. Top-1 and token match must
be equal. KL must be within 1e-4 absolute, because different CPUs can round
bf16 differently. The repeated runs must match exactly.

`tests/test_reproduce.py` runs fast mode whenever torch, transformers,
llama-cpp-python and onnxruntime are installed. `--fast --write-expected`
regenerates the expected file after a deliberate change.

## When numbers differ

- **Full mode differs after a code change:** the change altered a result.
  Check whether that was intended, then `--write` and commit the new files
  with an explanation in NOTES.md.
- **Full mode differs with no code change:** the saved runs differ, e.g.
  re-collected with other library versions. Each run's `run.json` records the
  versions.
- **Fast mode differs on another machine** by more than the tolerance: report
  it. That would be a real engine difference.
