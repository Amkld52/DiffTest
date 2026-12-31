"""How much do near-identical setups differ? A yardstick for 'normal noise'."""
import gc

import numpy as np
import torch

from difftest.runners.hf import HFRunner

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
N_NEW = 16
TEXTS = [
    "The capital of France is",
    "def add(a, b):\n    return",
    "2 + 2 =",
    "Water boils at a temperature of",
    "The largest planet in our solar system is",
    "import numpy as np\nx = np.array([1, 2, 3])\nprint(x.",
    "भारत की राजधानी है",
    "عاصمة مصر هي",
    "中国的首都是",
    "Roses are red, violets are",
]


def softmax(x):
    x = x.astype(np.float64)
    e = np.exp(x - x.max())
    return e / e.sum()


def run(precision):
    r = HFRunner()
    r.load(MODEL, precision=precision)
    gens = r.generate(TEXTS, max_new_tokens=N_NEW)
    out = [g.token_ids for g in gens], [r.get_logits(t) for t in TEXTS]
    del r
    gc.collect()
    torch.cuda.empty_cache()
    return out


def compare(a, b):
    kls, top1, first = [], [], []
    for ta, tb, la, lb in zip(a[0], b[0], a[1], b[1]):
        n = min(len(ta), len(tb))
        first.append(next((i for i in range(n) if ta[i] != tb[i]), n))
        pa, pb = softmax(la), softmax(lb)
        kls.append(float(np.sum(pa * (np.log(pa + 1e-12) - np.log(pb + 1e-12)))))
        top1.append(int(np.argmax(la) == np.argmax(lb)))
    return np.mean(kls), np.max(kls), np.mean(top1), np.mean(first)


ref = run("fp16")
rows = [
    ("fp16 vs fp16 (rerun)", compare(ref, run("fp16"))),
    ("fp16 vs bf16", compare(ref, run("bf16"))),
    ("fp16 vs fp32", compare(ref, run("fp32"))),
]
print(f"\n{'comparison':<24}{'mean KL':>10}{'max KL':>10}{'top-1':>8}{'first diff':>12}")
for name, (m, mx, t, f) in rows:
    print(f"{name:<24}{m:>10.5f}{mx:>10.5f}{t:>8.2f}{f:>12.1f}")
