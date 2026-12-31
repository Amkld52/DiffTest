"""Run the HF runner on a few prompts and save results in the interface format.

Uses fp16 on a CUDA GPU and fp32 on a CPU-only machine (fp16 on CPU is slow
and poorly supported), and saves to results/hf_<precision>/.
"""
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
# fp16 needs a GPU to be worthwhile; on a CPU-only machine use fp32.
ON_GPU = torch.cuda.is_available()
PRECISION = "fp16" if ON_GPU else "fp32"
out_dir = Path(f"results/hf_{PRECISION}")
out_dir.mkdir(parents=True, exist_ok=True)  # np.save does not create folders

runner = HFRunner()
runner.load(MODEL, precision=PRECISION)
texts = [p[2] for p in PROMPTS]
gens = runner.generate(texts, max_new_tokens=16)

for (pid, category, prompt), gen in zip(PROMPTS, gens):
    logits = runner.get_logits(prompt)
    logits_path = out_dir / f"{pid}_logits.npy"
    np.save(logits_path, logits)
    record = {
        "prompt_id": pid, "category": category, "stack": "hf", "model": MODEL,
        "precision": PRECISION, "text": gen.text, "token_ids": gen.token_ids,
        "logits_path": str(logits_path),
        "meta": {"torch": torch.__version__,
                 # get_device_name(0) crashes without a GPU, so record None.
                 "gpu": torch.cuda.get_device_name(0) if ON_GPU else None},
    }
    (out_dir / f"{pid}.json").write_text(json.dumps(record, indent=2))
    print(pid, repr(gen.text), "| logits shape:", logits.shape)
