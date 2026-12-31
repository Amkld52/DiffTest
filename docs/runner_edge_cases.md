# Runner behaviour on awkward inputs

Tests: `tests/test_runners_tiny.py` (the "Awkward inputs" section), run for
all three runners on the tiny test models in the CI `runners` job.

## What was checked

| input | HF | llama.cpp | ONNX Runtime |
|---|---|---|---|
| empty prompt `""` | **fixed**: clear error | **fixed**: clear error (was silently wrong) | **fixed**: clear error |
| about 400 tokens ("word " x 400) | works | **fixed**: clear error past `n_ctx` | works |
| emoji, Arabic, Chinese, zero-width space, combining accent | works | works | works |
| repeated spaces, newlines, tabs | works | works | works |
| a single token (`"a"`) | works | works | works |
| stop token as the first generated token | empty output | empty output | empty output |

"Works" means: finite logits, the first generated token equals the top logit,
and activations returned. The stop-token case is forced in the tests by
making each runner treat its own first predicted token as a stop token. The
result must be `token_ids == []` and `text == ""`, with no error.

## Fixes (minimal, inside the runners; the shared interface is unchanged)

**1. Empty prompt.** There is no token to predict from, so no runner can give
a meaningful answer. Before the fix the three runners disagreed:
- **HF and ONNX Runtime** failed deep inside the model ("cannot reshape
  tensor of 0 elements", "Non-zero status code returned while running
  Reshape node").
- **llama.cpp** *returned a result*: its generation and logits came from
  index -1 of an empty score array, i.e. meaningless numbers, and only
  `get_activations` failed.

All three now raise `ValueError("empty prompt: there is no token to predict
from")` before running the model: `HFRunner._encode`, `OnnxRuntimeRunner._tokens`
and `LlamaCppRunner._tokens`.

**2. Prompt longer than llama.cpp's context.** With the tiny model's
`n_ctx=128`, a 400-token prompt failed with a numpy error ("could not
broadcast input array from shape (128,) into shape (0,)"). `generate` and
`get_logits` now check first and raise `ValueError("... tokens do not fit in
the context size n_ctx=128; load with a larger n_ctx")`. During generation
the same check runs before each new token, at the point where llama.cpp
would previously have failed. `get_activations` is unchanged, because it
builds a temporary context exactly as long as the prompt, so long prompts
already worked there.

## Effect on results

None. No saved run used an empty prompt. The longest prompt in any saved
run is 245 tokens (GPT-2 Medium, whose tokenizer splits Hindi and Arabic
into many byte-level tokens; 153-179 for the other models). With 16
generated tokens, that is well inside the 2,048-token context the runner
uses by default. HF and ONNX Runtime have no such limit at these lengths.

## Not covered

- Prompts longer than a model's trained context (thousands of tokens) on HF
  and ONNX: not tested.
- Batched generation: every runner generates one prompt at a time by design.
