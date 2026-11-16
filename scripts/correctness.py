"""How close does each benchmark configuration stay to the reference?

Reference: HF fp32 on CPU. For every configuration in benchmark.py (same
model, same setups) and the 21 category prompts we measure:
  mean_kl / max_kl   KL divergence of the next-token distribution (0 = same)
  top1               share of prompts where the most likely next token agrees
  token_match        share of generated tokens (16 per prompt) that match
Saved to results/correctness.json, which recommend.py combines with
results/benchmark.json. These small metric helpers will move to
difftest.metrics once Person B's package has them.
"""
import gc
import json
import os

import numpy as np
import torch
from benchmark import CONFIGS, MODEL, make_runner
from category_prompts import PROMPTS

REFERENCE = "hf fp32 cpu"
N_NEW = 16
TEXTS = [t for _, t in PROMPTS]


def kl(ref_logits, logits):
    """KL(reference || other) between the two softmax distributions."""
    def log_softmax(x):
        x = x.astype(np.float64)
        x = x - x.max()
        return x - np.log(np.exp(x).sum())
    lp, lq = log_softmax(ref_logits), log_softmax(logits)
    return float(np.sum(np.exp(lp) * (lp - lq)))


def token_match(a, b):
    """Matching positions divided by the longer length (1.0 if both empty)."""
    if not a and not b:
        return 1.0
    return sum(x == y for x, y in zip(a, b)) / max(len(a), len(b))


def collect(label):
    """Load one configuration, get logits and greedy tokens, then free it."""
    runner, model_id, options = make_runner(label)
    runner.load(model_id, **options)
    logits = [runner.get_logits(t) for t in TEXTS]
    tokens = [g.token_ids for g in runner.generate(TEXTS, max_new_tokens=N_NEW)]
    del runner
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return logits, tokens


ref_logits, ref_tokens = collect(REFERENCE)
results = []
for label in CONFIGS:
    if label == REFERENCE:
        continue
    if "cuda" in label and not torch.cuda.is_available():
        print(f"skip {label}: no CUDA GPU")
        continue
    print(f"running {label} ...", flush=True)
    logits, tokens = collect(label)
    kls = [kl(a, b) for a, b in zip(ref_logits, logits)]
    results.append({
        "config": label,
        "mean_kl": float(np.mean(kls)),
        "max_kl": float(np.max(kls)),
        "top1": float(np.mean([np.argmax(a) == np.argmax(b)
                               for a, b in zip(ref_logits, logits)])),
        "token_match": float(np.mean([token_match(a, b)
                                      for a, b in zip(ref_tokens, tokens)])),
    })

print(f"\nvs {REFERENCE} | {MODEL} | {len(TEXTS)} prompts | {N_NEW} new tokens")
print(f"{'config':<22}{'mean KL':>10}{'max KL':>10}{'top-1':>8}{'tok match':>11}")
for r in results:
    print(f"{r['config']:<22}{r['mean_kl']:>10.4f}{r['max_kl']:>10.4f}"
          f"{r['top1']:>8.2f}{r['token_match']:>11.2f}")

os.makedirs("results", exist_ok=True)
with open("results/correctness.json", "w", encoding="utf-8") as f:
    json.dump({"model": MODEL, "reference": REFERENCE, "prompts": len(TEXTS),
               "new_tokens": N_NEW, "results": results}, f, indent=2)
print("\nsaved results/correctness.json")
