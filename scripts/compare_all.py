"""Compare HF int8, HF int4 and llama.cpp Q8 against the HF fp16 reference.

Defaults to Qwen2.5-0.5B. Another model, for example:
  python scripts/compare_all.py --model Qwen/Qwen2.5-1.5B-Instruct \
      --gguf models/qwen2.5-1.5b-instruct-q8_0.gguf
"""
import argparse
import gc

import numpy as np
import torch

from difftest.runners.hf import HFRunner
from difftest.runners.llamacpp import LlamaCppRunner

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct",
                    help="Hugging Face model id")
parser.add_argument("--gguf", default="models/qwen2.5-0.5b-instruct-q8_0.gguf",
                    help="path to the matching llama.cpp Q8 file")
args = parser.parse_args()
MODEL, GGUF = args.model, args.gguf
N_NEW = 16
PROMPTS = [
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


def run(runner):
    gens = runner.generate(PROMPTS, max_new_tokens=N_NEW)
    logits = [runner.get_logits(p) for p in PROMPTS]
    return [g.token_ids for g in gens], logits


def free(runner):
    del runner
    gc.collect()
    torch.cuda.empty_cache()


results = {}
ref = HFRunner()
ref.load(MODEL, precision="fp16")
ref_tokens, ref_logits = run(ref)
free(ref)

def _hf(prec):
    r = HFRunner()
    r.load(MODEL, precision=prec)
    return r


def _lc():
    r = LlamaCppRunner()
    r.load(GGUF)
    return r


for label, make in [("hf int8", lambda: _hf("int8")),
                    ("hf int4", lambda: _hf("int4")),
                    ("llama.cpp q8", _lc)]:
    runner = make()
    toks, logs = run(runner)
    free(runner)
    match, first, kls, top1 = [], [], [], []
    for rt, t, rl, l in zip(ref_tokens, toks, ref_logits, logs):
        n = min(len(rt), len(t))
        m = sum(a == b for a, b in zip(rt[:n], t[:n]))
        match.append(m / max(len(rt), len(t), 1))
        fd = next((i for i in range(n) if rt[i] != t[i]), n)
        first.append(fd)
        pa, pb = softmax(rl), softmax(l)
        kls.append(float(np.sum(pa * (np.log(pa + 1e-12) - np.log(pb + 1e-12)))))
        top1.append(int(np.argmax(rl) == np.argmax(l)))
    results[label] = (np.mean(match), np.mean(first), np.mean(kls), np.mean(top1))

print("\nReference: HF fp16 | model:", MODEL, "| prompts:", len(PROMPTS), "| new tokens:", N_NEW)
print(f"{'setup':<14}{'token match':>13}{'avg first diff':>16}{'mean KL':>10}{'top-1 agree':>13}")
for k, (m, f, kl, t1) in results.items():
    print(f"{k:<14}{m:>13.2f}{f:>16.1f}{kl:>10.4f}{t1:>13.2f}")
