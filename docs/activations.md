# Layer activations

`get_activations(prompt, layers=None)` returns `{layer index: 1-D float32 array}`:
the hidden state of the **last prompt token** at each layer.

## Numbering (same for every runner)

| Key | Meaning | HF | llama.cpp tensor |
|---|---|---|---|
| 0 | embedding output | `hidden_states[0]` | `embd` (older versions: `inp_embd`) |
| i (1 .. L-1) | output of layer i | `hidden_states[i]` | `l_out-(i-1)` |
| L | last layer, **after the final norm** | `hidden_states[L]` | `result_norm` |

L is the number of transformer layers (24 for Qwen2.5-0.5B, so keys 0..24).
Pass `layers=[...]` to get only some keys.

## Support

| Runner | Activations |
|---|---|
| HFRunner | yes (`output_hidden_states=True`) |
| OnnxRuntimeRunner | yes (matches HF within 1e-4 on the tiny test model) |
| LlamaCppRunner | yes, via llama.cpp's eval callback; tested on CPU only |

## How the llama.cpp version works

llama.cpp can call a Python function for every named tensor it computes (an
"eval callback"). `get_activations` opens a temporary context on the loaded
model with that callback, runs the prompt once, copies out the tensors above
and frees the context. It calls `libggml-base.so` (shipped inside
llama-cpp-python) through ctypes, so a llama-cpp-python upgrade could break it;
`tests/test_runners_tiny.py` would catch that.

## Comparing stacks

`python scripts/compare_layers.py` compares llama.cpp Q8 with HF fp32 on the 21
category prompts and writes `results/layer_compare.csv` (category, prompt,
layer, cosine, rel_l2). First run: one 0.5B model, 3-4 prompts per category,
no activation noise floor yet, so treat it as a starting point only.
