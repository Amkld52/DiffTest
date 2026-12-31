# Runner interface (draft v0.1)

Every inference stack implements `BaseRunner` in `difftest/runners/base.py`.

| Method | Input | Output |
|---|---|---|
| `load(model_id, **options)` | model name, options such as precision and device | nothing |
| `generate(prompts, max_new_tokens)` | list of prompt strings | list of `GenerationResult` (prompt, text, token_ids) |
| `get_logits(prompt)` | one prompt string | 1-D NumPy float array of next-token scores |
| `get_activations(prompt, layers)` | prompt, optional layer list | dict of layer index to NumPy array (optional for now) |

Decoding is greedy, so results are repeatable.

## Result record (saved as JSON, one per prompt and stack)

```json
{
  "prompt_id": "p014",
  "category": "code",
  "stack": "hf",
  "model": "Qwen/Qwen2.5-1.5B-Instruct",
  "precision": "fp16",
  "text": "...",
  "token_ids": [1, 2, 3],
  "logits_path": "results/hf_fp16/p014_logits.npy",
  "meta": {"torch": "2.11.0", "gpu": "RTX 5050 Laptop", "driver": "..."}
}
```

Logits are stored as `.npy` files and referenced by path. This format is a draft: Person B should comment on any change before it is merged.
