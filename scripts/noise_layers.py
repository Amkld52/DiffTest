"""Activation noise floor: how far apart are layer outputs when nothing is wrong?

Every comparison below uses the same weights and a setup that should be
harmless, so the differences it finds are "normal noise". Layer bisection can
then treat a gap well above these numbers as a real divergence.

  rerun     HF fp32 CPU vs the same again        (is the reference repeatable?)
  cpu-gpu   HF fp32 CPU vs HF fp32 GPU           (different hardware kernels)
  onnx      HF fp32 CPU vs ONNX Runtime fp32 CPU (different engine)
  fp16      HF fp32 CPU vs HF fp16 GPU           (half precision)
  bf16      HF fp32 CPU vs HF bf16 GPU           (half precision, other format)

Per layer we report the worst (max) relative L2 difference over all prompts,
because a threshold must cover the worst normal case, plus the mean. All rows
go to results/noise_layers.csv. GPU rows are skipped without CUDA.
"""
import csv
import gc
import os

import numpy as np
import torch
from category_prompts import PROMPTS

from difftest.runners.hf import HFRunner
from difftest.runners.onnxrt import OnnxRuntimeRunner

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
OUT = "results/noise_layers.csv"
TEXTS = [t for _, t in PROMPTS]


def activations(make):
    """Load one runner, collect activations for every prompt, then free it."""
    runner = make()
    acts = [runner.get_activations(t) for t in TEXTS]
    del runner
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return acts


def hf(precision, device):
    def make():
        r = HFRunner()
        r.load(MODEL, precision=precision, device=device)
        return r
    return make


def onnx():
    r = OnnxRuntimeRunner()
    r.load(MODEL)
    return r


def rel_l2(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def cosine(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


ref = activations(hf("fp32", "cpu"))
setups = {"rerun": hf("fp32", "cpu"), "onnx": onnx}
if torch.cuda.is_available():
    setups.update({"cpu-gpu": hf("fp32", "cuda"), "fp16": hf("fp16", "cuda"),
                   "bf16": hf("bf16", "cuda")})
else:
    print("no CUDA GPU: skipping cpu-gpu, fp16 and bf16")

rows = []
for name, make in setups.items():
    print(f"running {name} ...", flush=True)
    for (cat, text), a, b in zip(PROMPTS, activations(make), ref):
        for layer in sorted(b):
            rows.append({"comparison": name, "category": cat, "prompt": text,
                         "layer": layer, "cosine": cosine(a[layer], b[layer]),
                         "rel_l2": rel_l2(a[layer], b[layer])})

os.makedirs("results", exist_ok=True)
with open(OUT, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

names = list(setups)
layers = sorted({r["layer"] for r in rows})
for stat, fn in [("max", np.max), ("mean", np.mean)]:
    print(f"\n{stat.capitalize()} relative L2 vs HF fp32 CPU, {MODEL}, "
          f"{len(TEXTS)} prompts (0 = identical)")
    print(f"{'layer':>5}" + "".join(f"{n:>11}" for n in names))
    for layer in layers:
        vals = [fn([r["rel_l2"] for r in rows
                    if r["comparison"] == n and r["layer"] == layer]) for n in names]
        print(f"{layer:>5}" + "".join(f"{v:>11.2e}" for v in vals))
print(f"\nAll {len(rows)} rows saved to {OUT}")
