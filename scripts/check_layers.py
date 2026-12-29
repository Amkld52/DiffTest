"""Does llama.cpp layer i match Hugging Face layer i better than i-1 or i+1?"""
import numpy as np

from difftest.runners.hf import HFRunner
from difftest.runners.llamacpp import LlamaCppRunner

PROMPTS = ["The capital of France is", "def add(a, b):\n    return", "भारत की राजधानी है"]

hf = HFRunner()
hf.load("Qwen/Qwen2.5-0.5B-Instruct", precision="fp32", device="cpu")
lc = LlamaCppRunner()
lc.load("models/qwen2.5-0.5b-instruct-q8_0.gguf")


def rel_l2(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


for p in PROMPTS:
    a_hf, a_lc = hf.get_activations(p), lc.get_activations(p)
    mismatches, worst = [], (0.0, -1)
    for i in sorted(a_lc):
        errs = {j: rel_l2(a_lc[i], a_hf[j]) for j in (i - 1, i, i + 1) if j in a_hf}
        if min(errs, key=errs.get) != i:
            mismatches.append(i)
        worst = max(worst, (errs[i], i))
    print(f"{p!r}: indices HF={len(a_hf)} llama.cpp={len(a_lc)}")
    print(f"  best match is NOT the same index at: {mismatches or 'none'}")
    print(f"  largest relative error at the matching index: {worst[0]:.3f} (index {worst[1]})")
