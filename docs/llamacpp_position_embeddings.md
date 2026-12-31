# Note: llama.cpp activation index 0 and learned position embeddings

## The problem

DiffTest numbers hidden states the same way for every engine
(`docs/activations.md`): index 0 is the input to the first layer, and index
*i* is the output of layer *i*. In llama.cpp the runner reads these from
named tensors while the model runs, and index 0 came from the tensor `embd`,
which holds the token embeddings.

That is correct for models whose position information is applied inside
attention (rotary positions: Qwen, Llama-style models such as SmolLM2 and
Granite, and Pythia). GPT-2 instead **adds a learned position vector** to
each token embedding before the first layer. Hugging Face's index 0 is that
sum, but llama.cpp's `embd` comes before the addition. On GPT-2 Medium,
index 0 was therefore 66% apart (relative L2), while every other index
matched within 1%. That gap came from comparing two different quantities,
not from the engines.

## The fix

`LlamaCppRunner.get_activations` (`difftest/runners/llamacpp.py`) now also
listens for llama.cpp's `inpL` tensor (embeddings plus positions). When a
model has one, index 0 comes from `inpL`; otherwise it comes from `embd`, as
before. Nothing else in the runner, or in the shared interface, changed.

## Which models it affects

The tensor names llama.cpp produced on one prompt were listed for three
models:
- **GPT-2 Medium:** `embd`, then `pos_embd`, then `inpL`. Affected, index 0
  only.
- **Pythia-410M** and **Qwen2.5-0.5B:** `embd` but no `inpL`. Unaffected.

Llama-style models (SmolLM2, Granite) use rotary positions as well and have
no learned position embeddings. Generations, logits and every index other
than 0 are untouched for all models.

## How it was tested

- **GPT-2 Medium, two prompts:** index 0 went from 0.66 to 0.0053-0.0056
  relative L2, the size expected from 8-bit embeddings. Index 1 and the last
  index were unchanged.
- **Pythia-410M:** index 0 stayed at 0.0053-0.0071, as before.
- **The tiny-model runner tests** (`tests/test_runners_tiny.py`, 28 tests)
  pass.
- **Re-run on the Qwen models, against the CSVs saved before the change:**
  - `compare_layers.py` on Qwen2.5-0.5B (fp32 and bf16 references, 525 rows
    each) and on Qwen2.5-1.5B (bf16 reference, 609 rows, run alone)
    produced **byte-identical** CSVs (`results/layer_compare*_recheck.csv`
    vs the saved `results/layer_compare*.csv`). The summary numbers match
    `docs/layers_1.5b.md` exactly (0.077, 0.078 and 0.075).
  - `check_layers.py` gave the same output as before on both models: no
    off-by-one, and largest errors 0.079 / 0.091 / 0.116 (0.5B) and
    0.073 / 0.078 / 0.119 (1.5B).

There is no tiny GPT-2 GGUF in the test suite, so this fix is covered by
the manual checks above, not by an automated test.
