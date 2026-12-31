"""What can 129 prompts detect? Interval widths for every setup and difference.

From the saved per-prompt values (results/<model>/runs-extended/), for each
model:
  - each setup's mean KL and top-1 agreement vs HF fp32, with the 95%
    bootstrap interval and its half-width: a difference smaller than about
    this half-width cannot be told from 0 with these prompts;
  - paired differences in mean KL between llama.cpp setups of the same model
    (same prompts, so each prompt's difference is resampled), with intervals:
    whether 129 prompts can separate, for example, Q8_0 from Q6_K.
Writes docs/figures/detectable.json. Data only.

Usage: python scripts/detectable.py
"""
import json
from pathlib import Path

import benchmark as b
import numpy as np
from collect_runs import run_dir
from correctness import kl

from difftest.bench import bootstrap_ci
from difftest.collect import load_run

MODELS = ["Qwen/Qwen2.5-0.5B-Instruct", "HuggingFaceTB/SmolLM2-360M-Instruct",
          "ibm-granite/granite-4.0-350m", "EleutherAI/pythia-410m",
          "openai-community/gpt2-medium"]
KINDS = ["f16", "q8", "q6_k", "q5_k_m", "q4_k_m"]
# Published files, then (Qwen only) the files converted and quantized here.
SETUPS = ([f"llama.cpp {k} cpu" for k in KINDS] + ["onnxruntime fp32 cpu"]
          + [f"llama.cpp {k} selfconv cpu" for k in KINDS])
# Each file type minus the next higher precision.
NEIGHBOURS = [("q8", "f16"), ("q6_k", "q8"), ("q5_k_m", "q6_k"), ("q4_k_m", "q5_k_m")]
PAIRS = ([(f"llama.cpp {a} cpu", f"llama.cpp {b} cpu") for a, b in NEIGHBOURS]
         + [(f"llama.cpp {a} selfconv cpu", f"llama.cpp {b} selfconv cpu") for a, b in NEIGHBOURS])
NAME = "detectable.json"  # written to docs/figures/ unless another folder is given


def per_prompt(ref, run):
    kls = np.array([kl(r.logits, o.logits) for r, o in zip(ref.records, run.records)])
    top1 = np.array([float(np.argmax(r.logits) == np.argmax(o.logits))
                     for r, o in zip(ref.records, run.records)])
    return kls, top1


def interval(values):
    lo, hi = bootstrap_ci(values)
    return {"mean": float(np.mean(values)), "ci": [lo, hi], "half_width": (hi - lo) / 2}


def main(out_dir=Path("docs/figures")):
    out = {}
    for model in MODELS:
        b.use_model(model, "")
        ref = load_run(run_dir("hf fp32 cpu", "extended"))
        data = {}
        for setup in SETUPS:
            if (run_dir(setup, "extended") / "run.json").exists():
                data[setup] = per_prompt(ref, load_run(run_dir(setup, "extended")))
        setups = {s: {"mean_kl": interval(k), "top1": interval(t)} for s, (k, t) in data.items()}
        pairs = {}
        for a, c in PAIRS:
            if a in data and c in data:
                d = interval(data[a][0] - data[c][0])
                d["excludes_zero"] = d["ci"][0] > 0 or d["ci"][1] < 0
                pairs[f"{a} - {c}"] = d
        out[model] = {"prompts": len(ref.records), "setups": setups, "pairs": pairs}
        print(model, {p: (round(v["mean"], 4), v["excludes_zero"]) for p, v in pairs.items()})
    (out_dir / NAME).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"saved {out_dir / NAME}")


if __name__ == "__main__":
    main()
