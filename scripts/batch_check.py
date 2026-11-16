"""Does batching change the answer? Single prompt vs padded batch (HF fp16)."""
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


def kl(a, b):
    pa, pb = softmax(a), softmax(b)
    return float(np.sum(pa * (np.log(pa + 1e-12) - np.log(pb + 1e-12))))


r = HFRunner()
r.load(MODEL, precision="fp16")
tok, model = r.tokenizer, r.model
tok.padding_side = "left"

single_logits = [r.get_logits(t) for t in TEXTS]
single_tokens = [g.token_ids for g in r.generate(TEXTS, max_new_tokens=N_NEW)]

enc = tok(TEXTS, return_tensors="pt", padding=True).to(r.device)
with torch.no_grad():
    naive = model(**enc).logits[:, -1, :].float().cpu().numpy()
    pos = (enc["attention_mask"].cumsum(-1) - 1).clamp(min=0)
    fixed = model(**enc, position_ids=pos).logits[:, -1, :].float().cpu().numpy()
    out = model.generate(**enc, max_new_tokens=N_NEW, do_sample=False)
batch_tokens = [o[enc["input_ids"].shape[1]:].tolist() for o in out]

naive_kl = [kl(single_logits[i], naive[i]) for i in range(len(TEXTS))]
fixed_kl = [kl(single_logits[i], fixed[i]) for i in range(len(TEXTS))]


def trim(ids):
    return ids[: ids.index(tok.eos_token_id)] if tok.eos_token_id in ids else ids


same = sum(trim(a) == trim(b) for a, b in zip(single_tokens, batch_tokens))
print(f"\nBatch of {len(TEXTS)} vs one at a time (HF fp16)")
print(f"{'method':<44}{'mean KL':>10}{'max KL':>10}")
print(f"{'batched, no position_ids (naive)':<44}{np.mean(naive_kl):>10.5f}{np.max(naive_kl):>10.5f}")
print(f"{'batched, position_ids from attention mask':<44}{np.mean(fixed_kl):>10.5f}{np.max(fixed_kl):>10.5f}")
print(f"generate(): identical tokens in {same}/{len(TEXTS)} prompts")
print("prompt lengths (tokens):", [int(m.sum()) for m in enc["attention_mask"]])
