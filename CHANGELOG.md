# Changelog

All notable changes to DiffTest. There is no release yet: everything below is
**unreleased**. Pull requests #1 (runner interface), #3 and #4 are merged into
`main`; later work is in stacked pull requests from #5 on, each based on the
one before, and is not all listed here yet. The metrics package is in #2 and
is not included here. Commit ids are given in brackets.

## Unreleased

### Runners (`difftest/runners/`)
- One interface (`BaseRunner`) with three engines: Hugging Face
  (fp32/fp16/bf16, int8/int4 on GPU), llama.cpp (GGUF) and ONNX Runtime (fp32,
  CPU) [4fd2965, e42d2cf, 3854d2c, 7ea2994, 5e8184d].
- Per-layer activations from llama.cpp via an eval callback, numbered like
  Hugging Face [a71810c, 7c0a6af].
- Plain greedy decoding and the same stop-token rules in every runner
  [eb9270e].
- ONNX exports pinned to the exact model commit [6b901ce].
- Clear error for int8/int4 without a GPU [f77b63a], and for GPU layers on a
  llama.cpp build without GPU support [7062231].
- llama.cpp activation index 0 includes learned position embeddings (GPT-2)
  [06448a4, re-checked in 99259cb].
- Clear errors for empty prompts (all runners) and for prompts that do not
  fit llama.cpp's context (`docs/runner_edge_cases.md`).

### Measurement
- Saved runs with provenance: model version, library versions, machine
  [3a655ce].
- Correctness: KL, top-1 and token match with 95% bootstrap CIs, overall and
  per category [08b603f].
- Fair speed benchmark (warm-up, repeats, isolated processes) and a Pareto
  table and chart [245db4f, cda585e].
- Noise-floor data: rerun, ONNX and bf16, with mean and 95th/99th percentiles
  [5169273, ab21a01].
- Recommender: the fastest setup inside limits given by the user
  [c0d8eab, f2ec2cc, 47a94b6]. It refuses NaN limits and duplicate rows, and
  handles single-run and multi-run speeds together (`docs/recommender_eval.md`).
- Deeper analysis and sample-size analysis (`docs/results.md`,
  `docs/prompt_count.md`).

### Data and results
- Prompt sets: 21, then 129 prompts in six categories [08b603f]; 105 varied
  prompts in five new categories [18bdb9d].
- Five model families on CPU: Qwen2.5-0.5B, SmolLM2-360M [e665ff5],
  Granite-4.0-350M [9208861], Pythia-410M [06448a4] and GPT-2 Medium
  [99259cb]. Qwen2.5-1.5B layer comparison [52c7d43].
- `docs/results.md` for readers outside the team [1872196, 18bdb9d].

### Tools
- `scripts/reproduce.py`: rebuilds and checks every published number
  [7426d7d].
- The `difftest` command (compare, bench, recommend, reproduce) with a
  config file [22b101c].
- Worked example on a tiny model [0759990].
- GPU run guide, untested [7062231].

### Build and CI
- `pyproject.toml` [f48e888]; pinned CPU Dockerfile [df70592].
- CI: lint and tests [9789fe6]; real runners on tiny models [948fb49]; Docker
  image build, light tests and example inside it [030a64e, 2ccece0].
- Fixes: llama.cpp built for a generic CPU and compiled fresh in CI
  [ca214c5, 5d7859e]; light job without torch [ca214c5].
