"""Run the HF runner on a few prompts and save results in the interface format."""
import json
from pathlib import Path

import numpy as np
import torch

from difftest.runners.hf import HFRunner

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
PROMPTS = [
    ("p001", "english", "The capital of France is"),
    ("p002", "code", "def add(a, b):\n    return"),
    ("p003", "numbers", "2 + 2 ="),
]
out_dir = Path("results/hf_fp16")

runner = HFRunner()
runner.load(MODEL, precision="fp16")
texts = [p[2] for p in PROMPTS]
gens = runner.generate(texts, max_new_tokens=16)

for (pid, category, prompt), gen in zip(PROMPTS, gens):
    logits = runner.get_logits(prompt)
    logits_path = out_dir / f"{pid}_logits.npy"
    np.save(logits_path, logits)
    record = {
        "prompt_id": pid, "category": category, "stack": "hf", "model": MODEL,
        "precision": "fp16", "text": gen.text, "token_ids": gen.token_ids,
        "logits_path": str(logits_path),
        "meta": {"torch": torch.__version__, "gpu": torch.cuda.get_device_name(0)},
    }
    (out_dir / f"{pid}.json").write_text(json.dumps(record, indent=2))
    print(pid, repr(gen.text), "| logits shape:", logits.shape)
