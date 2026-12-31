"""Copy the numbers the docs need from results/ into one committed file.

results/ holds the saved runs and per-model result files; it is not in git
(about 90 MB per setup and model). The docs' tables must be regenerable from
a fresh clone, so the fields they use are copied, unchanged, into
docs/figures/results_snapshot.json:

  correctness   every setup's scores vs HF fp32 on the 129 prompts, with 95%
                CIs, per model (results/<model>/correctness-extended.json)
  gpu_21        Qwen's 21-prompt results, including the GPU setups
                (results/Qwen--Qwen2.5-0.5B-Instruct/correctness.json)
  thread_noise  results/<model>/thread_noise.json, where present

Every entry records the file it came from.
Usage: python scripts/snapshot_results.py
"""
import json
from pathlib import Path

import benchmark as b

MODELS = ["Qwen/Qwen2.5-0.5B-Instruct", "HuggingFaceTB/SmolLM2-360M-Instruct",
          "ibm-granite/granite-4.0-350m", "EleutherAI/pythia-410m",
          "openai-community/gpt2-medium"]
KEEP = ["config", "prompts", "mean_kl", "mean_kl_ci", "max_kl", "top1", "top1_ci",
        "token_match", "token_match_ci"]
NAME = "results_snapshot.json"  # written to docs/figures/ unless another folder is given


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def scores(path):
    data = load(path)
    return {"source": str(path), "reference": data["reference"], "prompts": data["prompts"],
            "results": [{k: r[k] for k in KEEP if k in r} for r in data["results"]]}


def main(out_dir=Path("docs/figures")):
    out = {"correctness": {}, "correctness_varied": {}, "gpu_21": None, "thread_noise": {}}
    for model in MODELS:
        b.use_model(model, "")
        folder = b.results_dir()
        out["correctness"][model] = scores(folder / "correctness-extended.json")
        if (folder / "correctness-varied.json").exists():
            out["correctness_varied"][model] = scores(folder / "correctness-varied.json")
        if (folder / "thread_noise.json").exists():
            out["thread_noise"][model] = {"source": str(folder / "thread_noise.json"),
                                          **load(folder / "thread_noise.json")}
    b.use_model(MODELS[0], "")
    out["gpu_21"] = scores(b.results_dir() / "correctness.json")
    (out_dir / NAME).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"saved {out_dir / NAME}")


if __name__ == "__main__":
    main()
