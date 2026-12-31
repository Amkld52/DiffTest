"""Collect the 5-run speed benchmarks of every model into one summary file.

Reads results/<model>/benchmark-runs5.json (benchmark.py --runs 5, one setup
per command, --merge) and writes docs/figures/speed_runs5.json with, per
setup: the median tokens/s over the runs, the slowest and fastest run, the
interquartile range, the number of runs, peak RAM, and the machine.
Committed, so the tables in the docs can be regenerated from a fresh clone.

Usage: python scripts/summarise_speed.py
"""
import json
from pathlib import Path

import benchmark as b
import numpy as np

MODELS = ["Qwen/Qwen2.5-0.5B-Instruct", "HuggingFaceTB/SmolLM2-360M-Instruct",
          "ibm-granite/granite-4.0-350m", "EleutherAI/pythia-410m",
          "openai-community/gpt2-medium"]
NAME = "speed_runs5.json"  # written to docs/figures/ unless another folder is given


def summarise(bench):
    """Per setup: spread of tokens/s over the individual runs."""
    rows = {}
    for row in bench["results"]:
        runs = [r["tokens_per_s"] for r in bench["raw"] if r["config"] == row["config"]]
        q1, q3 = np.percentile(runs, [25, 75])
        rows[row["config"]] = {"runs": len(runs), "median": float(np.median(runs)),
                               "min": float(min(runs)), "max": float(max(runs)),
                               "iqr": [float(q1), float(q3)],
                               "peak_ram_mb": row["peak_ram_mb"],
                               "latency_ms": row["latency_ms"]}
    return rows


def main(out_dir=Path("docs/figures")):
    out = {}
    for model in MODELS:
        b.use_model(model, "")
        path = b.results_dir() / "benchmark-runs5.json"
        if not path.exists():
            print(f"skip {model}: no {path}")
            continue
        bench = json.loads(path.read_text(encoding="utf-8"))
        out[model] = {"source": str(path), "machine": bench["machine"],
                      "prompts": len(bench["prompts"]), "new_tokens": bench["new_tokens"],
                      "setups": summarise(bench)}
        print(model, {k: round(v["median"], 1) for k, v in out[model]["setups"].items()})
    (out_dir / NAME).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"saved {out_dir / NAME}")


if __name__ == "__main__":
    main()
