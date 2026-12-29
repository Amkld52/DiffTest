"""Does llama.cpp layer i match Hugging Face layer i better than i-1 or i+1?

If the layer numbering of the two stacks were off by one, the closest HF
layer to llama.cpp layer i would be i-1 or i+1. This checks that it is i.

Usage: python scripts/check_layers.py
       python scripts/check_layers.py --model Qwen/Qwen2.5-1.5B-Instruct \\
           --gguf models/qwen2.5-1.5b-instruct-q8_0.gguf --precision bf16
(bf16 halves the RAM; enough for checking the numbering, which does not
depend on small rounding differences.)
"""
import argparse

import numpy as np

from difftest.runners.hf import HFRunner
from difftest.runners.llamacpp import LlamaCppRunner

PROMPTS = ["The capital of France is", "def add(a, b):\n    return", "भारत की राजधानी है"]

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
parser.add_argument("--gguf", default="models/qwen2.5-0.5b-instruct-q8_0.gguf")
parser.add_argument("--precision", default="fp32", choices=["fp32", "bf16"])
args = parser.parse_args()

# HF first, then free it, so only one model is in memory at a time.
hf = HFRunner()
hf.load(args.model, precision=args.precision, device="cpu")
acts_hf = [hf.get_activations(p) for p in PROMPTS]
del hf
lc = LlamaCppRunner()
lc.load(args.gguf)


def rel_l2(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


print(f"{args.model}: llama.cpp Q8 vs HF {args.precision}")
for p, a_hf in zip(PROMPTS, acts_hf):
    a_lc = lc.get_activations(p)
    mismatches, worst = [], (0.0, -1)
    for i in sorted(a_lc):
        errs = {j: rel_l2(a_lc[i], a_hf[j]) for j in (i - 1, i, i + 1) if j in a_hf}
        if min(errs, key=errs.get) != i:
            mismatches.append(i)
        worst = max(worst, (errs[i], i))
    print(f"{p!r}: indices HF={len(a_hf)} llama.cpp={len(a_lc)}")
    print(f"  best match is NOT the same index at: {mismatches or 'none'}")
    print(f"  largest relative error at the matching index: {worst[0]:.3f} (index {worst[1]})")
