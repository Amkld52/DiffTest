# Worked example: DiffTest on a tiny model (CPU, a few minutes)

This walks through a full DiffTest run on a model small enough for any laptop:
`trl-internal-testing/tiny-Qwen2ForCausalLM-2.5`. It has Qwen2.5's design and
tokenizer but random weights (about 5 MB), so its text is nonsense. That
does not matter here: DiffTest compares *engines*, not answer quality.

## Run it

From a checkout with the pinned requirements installed (README, Quick start):

```bash
python examples/tiny/run_example.py            # work folder: ./difftest-example
python examples/tiny/run_example.py /tmp/dt    # or choose one
```

The first run downloads the tiny model (a few MB) and exports it to ONNX
(a few seconds). The whole example takes 1-3 minutes on a laptop CPU. It
runs three `difftest` commands, prints each one, and at the end checks the
scores against `expected/correctness.json`.

## Step 1: compare two setups

```bash
difftest compare --model trl-internal-testing/tiny-Qwen2ForCausalLM-2.5 \
    --setups "hf fp32 cpu,onnxruntime fp32 cpu"
```

This saves the outputs of HF fp32 (the reference) and ONNX Runtime fp32 on
the 21 category prompts, then scores ONNX against the reference. Expected
output: [expected/compare.txt](expected/compare.txt). How to read it:

- **mean KL** is how different the next-token probabilities are (0 =
  identical). Here it is about 1e-16, which prints as 0.0000: the two
  engines agree to about 16 digits. At that level float rounding can make the
  formula come out slightly below 0; KL cannot be negative, so DiffTest
  counts such values as 0 (and stops with an error if a value is below -1e-9,
  which rounding cannot explain).
- **top-1** is the share of prompts whose most likely next token is the same.
  Here it is 1.00.
- **tok match** is the share of the 16 generated tokens that are the same.
  Here it is 1.00.
- **[95% CI]** is the range the mean could plausibly take with another set of
  prompts like these.
- The `skip ...` lines name setups that were not run (GPU, llama.cpp). There
  is no tiny GGUF of this same model, so llama.cpp is left out of the
  example.

## Step 2: measure speed

```bash
difftest bench --model trl-internal-testing/tiny-Qwen2ForCausalLM-2.5 \
    --setups "hf fp32 cpu,onnxruntime fp32 cpu" --runs 1
```

This gives load time, latency, tokens per second and peak memory, each setup
in its own process. On a tiny model, ONNX Runtime is much faster than
PyTorch, because the fixed per-call overhead dominates. Do not read anything
into that for real models. Speeds differ between machines and runs, so this
step has no fixed expected output.

## Step 3: recommend a setup

```bash
difftest recommend --model trl-internal-testing/tiny-Qwen2ForCausalLM-2.5 \
    --max-mean-kl 0 --min-top1 1          # strict: exact match only
difftest recommend --model trl-internal-testing/tiny-Qwen2ForCausalLM-2.5 \
    --max-mean-kl 0.001 --min-top1 0.9    # loose
```

- **Strict limits:** the reference always passes (KL 0 by definition).
  Usually ONNX fails with its tiny KL shown
  ([expected/recommend_strict.txt](expected/recommend_strict.txt)). On some
  CPUs every ONNX value rounds to exactly 0; then ONNX passes too and, being
  faster, is recommended, which is also a correct answer.
- **Loose limits:** both setups pass and the faster one is recommended
  ([expected/recommend_loose.txt](expected/recommend_loose.txt), from one
  machine; the speeds on yours will differ).

The limits here are examples. DiffTest does not ship default limits:
choosing them is a separate decision (see `docs/noise_floor.md` for the data).

## Files

- `run_example.py`: runs the three steps and checks the result.
- `expected/correctness.json`: the scores the check compares against.
  Top-1 and token match must be equal; KL must be within 1e-6.
- `expected/*.txt`: sample console output from one run.
- `tests/test_example.py` runs this example, so a change that breaks it
  fails the tests.
