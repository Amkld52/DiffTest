"""The whole speed-versus-correctness benchmark, for every available model.

For each model below whose GGUF file is present (GPU setups only with CUDA):
  1. collect_runs.py   save outputs for each setup (one process per setup)
  2. correctness.py    KL, top-1, token match against the HF fp32 reference
  3. benchmark.py      speed and memory, --runs fresh processes per setup
  4. pareto.py         best-trade-offs table and chart
Then every individual benchmark run, with its setup's correctness, goes to
results/bench.csv (one row per run).

Each step is its own process, so a large model's memory is freed between
steps. Usage: python scripts/bench_all.py [--runs 3] [--skip-collect]
"""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import benchmark as b
from pareto import build_points, noise_floor

from difftest.bench import pareto_front

SCRIPTS = Path(__file__).resolve().parent

# What to measure for each model. HF fp32 on the CPU, and the ONNX export,
# need about 4 bytes per parameter of RAM: fine for 0.5B, too much for 1.5B
# on an 8 GB machine. There the HF fp32 reference runs on the GPU instead,
# and no separate noise-floor setup is available.
MODELS = [
    {"model": "Qwen/Qwen2.5-0.5B-Instruct",
     "gguf": "models/qwen2.5-0.5b-instruct-q8_0.gguf",
     "reference": "hf fp32 cpu", "skip": []},
    {"model": "Qwen/Qwen2.5-1.5B-Instruct",
     "gguf": "models/qwen2.5-1.5b-instruct-q8_0.gguf",
     "reference": "hf fp32 cuda", "skip": ["hf fp32 cpu", "onnxruntime fp32 cpu"]},
    # A second model family (Llama architecture), small enough for CPU fp32.
    {"model": "HuggingFaceTB/SmolLM2-360M-Instruct",
     "gguf": "models/smollm2-360m-instruct-q8_0.gguf",
     "reference": "hf fp32 cpu", "skip": []},
    # A third family (IBM Granite, dense transformer).
    {"model": "ibm-granite/granite-4.0-350m",
     "gguf": "models/granite-4.0-350m-Q8_0.gguf",
     "reference": "hf fp32 cpu", "skip": []},
    # GPT-NeoX architecture; community GGUF (EleutherAI publishes none).
    {"model": "EleutherAI/pythia-410m",
     "gguf": "models/pythia-410m.Q8_0.gguf",
     "reference": "hf fp32 cpu", "skip": []},
    # GPT-2 architecture (learned position embeddings); community GGUF.
    {"model": "openai-community/gpt2-medium",
     "gguf": "models/gpt2-medium.Q8_0.gguf",
     "reference": "hf fp32 cpu", "skip": []},
]
CSV_FIELDS = ["model", "config", "stack", "run", "load_s", "latency_ms",
              "tokens_per_s", "new_tokens", "peak_ram_mb", "peak_gpu_mb",
              "reference", "mean_kl", "max_kl", "top1", "token_match",
              "noise_floor_kl", "best_trade_off"]


def step(script, model, *extra):
    """Run one script for one model in a fresh process; stop on failure."""
    cmd = [sys.executable, str(SCRIPTS / script), "--model", model["model"],
           "--gguf", model["gguf"], *extra]
    print(f"\n$ {' '.join(cmd[1:])}", flush=True)
    if subprocess.run(cmd, check=False).returncode != 0:
        sys.exit(f"{script} failed for {model['model']}")


def setups(model, has_cuda):
    """The configurations to run for this model on this machine."""
    b.use_model(model["model"], model["gguf"])  # so available() checks this model's files
    return [c for c in b.CONFIGS if c not in model["skip"]
            and (has_cuda or b.CONFIGS[c][1].get("device") != "cuda")
            and b.available(c)]


def csv_rows(model):
    """One row per benchmark run, with the setup's correctness attached."""
    b.use_model(model["model"], model["gguf"])
    folder = b.results_dir()
    bench = json.loads((folder / "benchmark.json").read_text(encoding="utf-8"))
    corr = json.loads((folder / "correctness.json").read_text(encoding="utf-8"))
    points = build_points(bench, corr)
    floor = noise_floor(points)
    best = {p["config"] for p in pareto_front(points, tolerance=floor or 0.0)}
    quality = {p["config"]: p for p in points}
    rows = []
    for run in bench["raw"]:
        q = quality.get(run["config"])
        if q is None:
            continue
        rows.append({"model": model["model"], "config": run["config"],
                     "stack": b.CONFIGS[run["config"]][0], "run": run["run"],
                     **{k: run[k] for k in ["load_s", "latency_ms", "tokens_per_s",
                                            "new_tokens", "peak_ram_mb", "peak_gpu_mb"]},
                     "reference": corr["reference"],
                     **{k: q[k] for k in ["mean_kl", "max_kl", "top1", "token_match"]},
                     "noise_floor_kl": floor, "best_trade_off": run["config"] in best})
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=3,
                        help="fresh benchmark processes per setup")
    parser.add_argument("--skip-collect", action="store_true",
                        help="reuse saved runs (outputs do not change between runs)")
    args = parser.parse_args()

    import torch
    has_cuda = torch.cuda.is_available()
    done = []
    for model in MODELS:
        if not Path(model["gguf"]).exists():
            print(f"skip {model['model']}: {model['gguf']} not found")
            continue
        configs = setups(model, has_cuda)
        if model["reference"] not in configs:
            print(f"skip {model['model']}: reference {model['reference']} cannot run here")
            continue
        if not args.skip_collect:
            for config in configs:  # one process per setup: memory freed each time
                step("collect_runs.py", model, "--only", config)
        step("correctness.py", model, "--reference", model["reference"])
        step("benchmark.py", model, "--runs", str(args.runs), "--only", ",".join(configs))
        step("pareto.py", model)
        done.append(model)

    rows = [row for model in done for row in csv_rows(model)]
    out = Path("results/bench.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nsaved {out}: {len(rows)} runs over {len(done)} model(s)")


if __name__ == "__main__":
    main()
