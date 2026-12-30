"""Noise-floor statistics on the 129 prompts, CPU only. Data, no thresholds.

How far apart are two setups that should give the same answer? Each
comparison is against the saved HF fp32 CPU run of the 129 prompts
(collect_runs.py --prompt-set extended):
  rerun   HF fp32 CPU again, in a new process   (is the reference repeatable?)
  onnx    ONNX Runtime fp32 CPU, the saved run  (another engine, same precision)
  bf16    HF bf16 CPU                           (lower precision, same engine)
The rerun and bf16 runs are saved like any other run (results/<model>/
runs-extended/hf-fp32-cpu-rerun/ and hf-bf16-cpu/) the first time.

Measured per prompt:
  each layer (last prompt token):  rel_l2 (0 = same) and cos_dist = 1 - cosine
  the next-token logits ("logits"): kl = KL(reference || other) and
                                     top1_diff = 1 if the top token differs
For every (comparison, layer, metric) the CSV holds the mean, the 95th and
99th percentile over prompts, and the max. With 129 prompts the 99th
percentile lies between the largest and second-largest value. For top1_diff
the mean is the share of prompts whose top token changed.

Writes results/<model>/noise_stats.csv (one row per comparison, layer and
metric). Choosing thresholds from these numbers is a separate decision.

Usage: python scripts/noise_stats.py [--model ... --gguf ...]
       python scripts/noise_stats.py --comparisons rerun,onnx ...
(--comparisons leaves some out, e.g. bf16 where it is too slow on a CPU.)
"""
import argparse
import csv

import benchmark as b
import numpy as np
from collect_runs import PROMPT_SETS, run_dir
from correctness import kl

from difftest.collect import collect, hub_commit, load_run, prompts_from

PROMPT_SET = "extended"
REFERENCE = "hf fp32 cpu"
# comparison name -> saved run label, and the HF precision to collect it with
# if it is not saved yet (None: must already exist, e.g. from collect_runs.py).
COMPARISONS = {"rerun": ("hf fp32 cpu rerun", "fp32"),
               "onnx": ("onnxruntime fp32 cpu", None),
               "bf16": ("hf bf16 cpu", "bf16")}
FIELDS = ["model", "comparison", "layer", "metric", "prompts",
          "mean", "p95", "p99", "max"]


def ensure_run(label, precision):
    """Collect an HF CPU run of the 129 prompts unless it is already saved."""
    folder = run_dir(label, PROMPT_SET)
    if (folder / "run.json").exists():
        return
    if precision is None:
        raise SystemExit(f"missing {folder}: run collect_runs.py --prompt-set "
                         f"{PROMPT_SET} first")
    from difftest.runners.hf import HFRunner  # needs torch, only here
    print(f"collecting {label} ...", flush=True)
    runner = HFRunner()
    runner.load(b.MODEL, precision=precision, device="cpu")
    collect(runner, prompts_from(PROMPT_SETS[PROMPT_SET]), folder, model=b.MODEL,
            precision=precision, device="cpu", model_version=hub_commit(b.MODEL),
            max_new_tokens=16)


def per_prompt(ref, other):
    """{(layer, metric): [one value per prompt]}; layer "logits" for the logits."""
    values = {}

    def add(layer, metric, value):
        values.setdefault((layer, metric), []).append(value)

    for r, o in zip(ref.records, other.records):
        if r.prompt != o.prompt:
            raise ValueError("runs used different prompts")
        add("logits", "kl", kl(r.logits, o.logits))
        add("logits", "top1_diff", float(np.argmax(r.logits) != np.argmax(o.logits)))
        acts_r, acts_o = r.activations, o.activations
        for layer in sorted(acts_r):
            x = acts_o[layer].astype(np.float64)
            y = acts_r[layer].astype(np.float64)
            add(layer, "rel_l2", float(np.linalg.norm(x - y) / np.linalg.norm(y)))
            add(layer, "cos_dist",
                float(1 - x @ y / (np.linalg.norm(x) * np.linalg.norm(y))))
    return values


def summarise(values):
    v = np.asarray(values, dtype=np.float64)
    p95, p99 = np.percentile(v, [95, 99])
    return {"prompts": len(v), "mean": float(v.mean()), "p95": float(p95),
            "p99": float(p99), "max": float(v.max())}


def main():
    parser = argparse.ArgumentParser()
    b.add_model_args(parser)
    parser.add_argument("--comparisons", default=",".join(COMPARISONS),
                        help="comma-separated subset of: " + ", ".join(COMPARISONS))
    args = parser.parse_args()
    b.use_model(args.model, args.gguf)
    chosen = {name: COMPARISONS[name] for name in args.comparisons.split(",")}

    for label, precision in chosen.values():
        ensure_run(label, precision)
    ref = load_run(run_dir(REFERENCE, PROMPT_SET))
    rows = []
    for name, (label, _) in chosen.items():
        other = load_run(run_dir(label, PROMPT_SET))
        for (layer, metric), vals in per_prompt(ref, other).items():
            rows.append({"model": b.MODEL, "comparison": name, "layer": layer,
                         "metric": metric, **summarise(vals)})

    out = b.results_dir() / "noise_stats.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{b.MODEL}: {len(ref.records)} prompts vs {REFERENCE}")
    for row in rows:
        # Print a short sample (logits, and rel_l2 at two layers); the CSV has all.
        if row["layer"] == "logits" or (row["metric"] == "rel_l2" and row["layer"] in (1, 12)):
            print(f"  {row['comparison']:<6} {row['layer']!s:<7} {row['metric']:<10}"
                  f" mean {row['mean']:.2e}  p95 {row['p95']:.2e}  p99 {row['p99']:.2e}"
                  f"  max {row['max']:.2e}")
    print(f"saved {out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
