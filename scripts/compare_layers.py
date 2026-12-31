"""Layer-by-layer comparison: llama.cpp Q8 against the HF fp32 reference.

For each prompt we take the hidden state of the last prompt token at every
layer (key 0 = embedding output, last key = after the final norm) from both
stacks and measure how far apart they are:
  cosine  - 1.0 means the two vectors point the same way
  rel_l2  - size of the difference divided by the size of the HF vector
Every number is also written to a CSV in results/ for later analysis.

Defaults to Qwen2.5-0.5B with the HF reference on CPU. A bigger model, with
the fp32 reference on the GPU to save RAM:
  python scripts/compare_layers.py --model Qwen/Qwen2.5-1.5B-Instruct \
      --gguf models/qwen2.5-1.5b-instruct-q8_0.gguf --device cuda \
      --out results/layer_compare_1.5b.csv
Without a GPU and with too little RAM for fp32 (1.5B needs about 6 GB), the
reference can be HF bf16 instead (--precision bf16). That reference is itself
about 2% away from fp32 (NOTES.md, activation noise floor), so read the
numbers as approximate.
"""
import argparse
import csv
import gc
import os
from collections import defaultdict

import numpy as np
from category_prompts import PROMPTS  # same 21 prompts as compare_by_category.py

from difftest.runners.hf import HFRunner
from difftest.runners.llamacpp import LlamaCppRunner

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct",
                    help="Hugging Face model id")
parser.add_argument("--gguf", default="models/qwen2.5-0.5b-instruct-q8_0.gguf",
                    help="path to the matching llama.cpp Q8 file")
parser.add_argument("--device", default="cpu",
                    help="where HF fp32 runs: cpu or cuda")
parser.add_argument("--precision", default="fp32", choices=["fp32", "bf16"],
                    help="HF reference precision (bf16 halves the RAM)")
parser.add_argument("--out", default="results/layer_compare.csv")
args = parser.parse_args()
MODEL, GGUF, OUT = args.model, args.gguf, args.out
TEXTS = [t for _, t in PROMPTS]

# Reference: HF fp32 (CPU by default, so it runs on any machine). Load one
# model at a time and free it afterwards, so a laptop's memory is enough.
hf = HFRunner()
hf.load(MODEL, precision=args.precision, device=args.device)
hf_tokens = [hf.tokenizer(t)["input_ids"] for t in TEXTS]
ref = [hf.get_activations(t) for t in TEXTS]
del hf
gc.collect()

lc = LlamaCppRunner()
lc.load(GGUF)
# Both stacks must see the same tokens, otherwise the comparison is meaningless.
for text, ids in zip(TEXTS, hf_tokens):
    assert lc._tokens(text) == ids, f"tokenizers disagree on {text!r}"
test = [lc.get_activations(t) for t in TEXTS]
del lc

rows = []  # one row per (prompt, layer)
for (cat, text), a, b in zip(PROMPTS, test, ref):
    for layer in sorted(b):
        x, y = a[layer].astype(np.float64), b[layer].astype(np.float64)
        cos = float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y)))
        rel = float(np.linalg.norm(x - y) / np.linalg.norm(y))
        rows.append({"category": cat, "prompt": text, "layer": layer,
                     "cosine": cos, "rel_l2": rel})

os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
with open(OUT, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

# Summary: mean per category and layer.
cats = list(dict.fromkeys(c for c, _ in PROMPTS))
layers = sorted({r["layer"] for r in rows})
for metric, label in [("cosine", "Mean cosine (1.0 = identical direction)"),
                      ("rel_l2", "Mean relative L2 difference (0 = identical)")]:
    groups = defaultdict(list)
    for r in rows:
        groups[(r["category"], r["layer"])].append(r[metric])
    print(f"\n{label}, llama.cpp Q8 vs HF {args.precision}, {MODEL}, "
          "3-4 prompts per category")
    print(f"{'layer':>5}" + "".join(f"{c:>10}" for c in cats))
    for layer in layers:
        print(f"{layer:>5}" + "".join(f"{np.mean(groups[(c, layer)]):>10.4f}"
                                      for c in cats))
print(f"\nAll {len(rows)} rows saved to {OUT}")
