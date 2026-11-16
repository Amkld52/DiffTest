"""Layer-by-layer comparison: llama.cpp Q8 against the HF fp32 reference.

For each prompt we take the hidden state of the last prompt token at every
layer (key 0 = embedding output, last key = after the final norm) from both
stacks and measure how far apart they are:
  cosine  - 1.0 means the two vectors point the same way
  rel_l2  - size of the difference divided by the size of the HF vector
Every number is also written to results/layer_compare.csv for later analysis.
"""
import csv
import gc
import os
from collections import defaultdict

import numpy as np

from difftest.runners.hf import HFRunner
from difftest.runners.llamacpp import LlamaCppRunner

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
GGUF = "models/qwen2.5-0.5b-instruct-q8_0.gguf"
OUT = "results/layer_compare.csv"
# Same prompts as compare_by_category.py, so the two reports line up.
PROMPTS = [
    ("english", "The capital of France is"),
    ("english", "Water boils at a temperature of"),
    ("english", "The largest planet in our solar system is"),
    ("english", "Roses are red, violets are"),
    ("code", "def add(a, b):\n    return"),
    ("code", "import numpy as np\nx = np.array([1, 2, 3])\nprint(x."),
    ("code", "for i in range(10):\n    print("),
    ("code", "class Dog:\n    def __init__(self, name):"),
    ("numbers", "2 + 2 ="),
    ("numbers", "The next number after 1, 2, 3, 4 is"),
    ("numbers", "100 divided by 4 is"),
    ("numbers", "7 * 8 ="),
    ("hindi", "भारत की राजधानी है"),
    ("hindi", "पानी का रंग होता है"),
    ("hindi", "मेरा नाम"),
    ("arabic", "عاصمة مصر هي"),
    ("arabic", "اللغة العربية هي"),
    ("arabic", "الشمس تشرق من"),
    ("chinese", "中国的首都是"),
    ("chinese", "我喜欢吃"),
    ("chinese", "今天的天气"),
]
TEXTS = [t for _, t in PROMPTS]

# Reference: HF fp32 on CPU (runs on any machine). Load one model at a time
# and free it afterwards, so a laptop's memory is enough.
hf = HFRunner()
hf.load(MODEL, precision="fp32", device="cpu")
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

os.makedirs("results", exist_ok=True)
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
    print(f"\n{label}, llama.cpp Q8 vs HF fp32, 3-4 prompts per category")
    print(f"{'layer':>5}" + "".join(f"{c:>10}" for c in cats))
    for layer in layers:
        print(f"{layer:>5}" + "".join(f"{np.mean(groups[(c, layer)]):>10.4f}"
                                      for c in cats))
print(f"\nAll {len(rows)} rows saved to {OUT}")
