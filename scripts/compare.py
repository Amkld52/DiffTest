"""First comparison: HF fp16 vs llama.cpp Q8 on the same prompts."""
import numpy as np

from difftest.runners.hf import HFRunner
from difftest.runners.llamacpp import LlamaCppRunner

PROMPTS = [
    "The capital of France is",
    "def add(a, b):\n    return",
    "2 + 2 =",
]

hf = HFRunner()
hf.load("Qwen/Qwen2.5-0.5B-Instruct", precision="fp16")
lc = LlamaCppRunner()
lc.load("models/qwen2.5-0.5b-instruct-q8_0.gguf")


def softmax(x):
    x = x.astype(np.float64)
    e = np.exp(x - x.max())
    return e / e.sum()


hf_gens = hf.generate(PROMPTS, max_new_tokens=16)
lc_gens = lc.generate(PROMPTS, max_new_tokens=16)

for prompt, a, b in zip(PROMPTS, hf_gens, lc_gens):
    n = min(len(a.token_ids), len(b.token_ids))
    matches = sum(x == y for x, y in zip(a.token_ids[:n], b.token_ids[:n]))
    first_diff = next((i for i in range(n) if a.token_ids[i] != b.token_ids[i]), None)
    la, lb = hf.get_logits(prompt), lc.get_logits(prompt)
    v = min(len(la), len(lb))
    pa, pb = softmax(la[:v]), softmax(lb[:v])
    kl = float(np.sum(pa * (np.log(pa + 1e-12) - np.log(pb + 1e-12))))
    top5 = len(set(np.argsort(la[:v])[-5:]) & set(np.argsort(lb[:v])[-5:]))
    print("PROMPT:", repr(prompt))
    print("  HF       :", repr(a.text))
    print("  llama.cpp:", repr(b.text))
    print(f"  token match {matches}/{max(len(a.token_ids), len(b.token_ids))}, "
          f"first difference at: {first_diff}")
    print(f"  logits: vocab sizes {len(la)}/{len(lb)}, top-5 overlap {top5}/5, KL {kl:.6f}")
