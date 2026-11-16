"""Per-category comparison against the HF fp16 reference."""
import gc
from collections import defaultdict

import numpy as np
import torch

from difftest.runners.hf import HFRunner
from difftest.runners.llamacpp import LlamaCppRunner

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
GGUF = "models/qwen2.5-0.5b-instruct-q8_0.gguf"
N_NEW = 16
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


def softmax(x):
    x = x.astype(np.float64)
    e = np.exp(x - x.max())
    return e / e.sum()


def run(runner):
    gens = runner.generate(TEXTS, max_new_tokens=N_NEW)
    return [g.token_ids for g in gens], [runner.get_logits(t) for t in TEXTS]


def free(runner):
    del runner
    gc.collect()
    torch.cuda.empty_cache()


def make_hf(prec):
    r = HFRunner()
    r.load(MODEL, precision=prec)
    return r


def make_lc():
    r = LlamaCppRunner()
    r.load(GGUF)
    return r


ref = make_hf("fp16")
ref_tokens, ref_logits = run(ref)
free(ref)

setups = [("hf int8", lambda: make_hf("int8")),
          ("hf int4", lambda: make_hf("int4")),
          ("llama.cpp q8", make_lc)]

table = {}
for label, make in setups:
    runner = make()
    toks, logs = run(runner)
    free(runner)
    per = defaultdict(lambda: {"kl": [], "top1": [], "first": []})
    for (cat, _), rt, t, rl, l in zip(PROMPTS, ref_tokens, toks, ref_logits, logs):
        n = min(len(rt), len(t))
        per[cat]["first"].append(next((i for i in range(n) if rt[i] != t[i]), n))
        pa, pb = softmax(rl), softmax(l)
        per[cat]["kl"].append(float(np.sum(pa * (np.log(pa + 1e-12) - np.log(pb + 1e-12)))))
        per[cat]["top1"].append(int(np.argmax(rl) == np.argmax(l)))
    table[label] = per

cats = list(dict.fromkeys(c for c, _ in PROMPTS))
print("\nMean KL vs HF fp16 (lower is closer), 3-4 prompts per category")
print(f"{'category':<10}" + "".join(f"{k:>14}" for k in table))
for c in cats:
    print(f"{c:<10}" + "".join(f"{np.mean(table[k][c]['kl']):>14.4f}" for k in table))
print("\nTop-1 agreement (1.00 = same most likely next token on every prompt)")
print(f"{'category':<10}" + "".join(f"{k:>14}" for k in table))
for c in cats:
    print(f"{c:<10}" + "".join(f"{np.mean(table[k][c]['top1']):>14.2f}" for k in table))
print("\nAverage position of first different token (16 = never differs)")
print(f"{'category':<10}" + "".join(f"{k:>14}" for k in table))
for c in cats:
    print(f"{c:<10}" + "".join(f"{np.mean(table[k][c]['first']):>14.1f}" for k in table))
