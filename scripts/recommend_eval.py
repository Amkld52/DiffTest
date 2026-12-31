"""Check recommend.py on every model's saved results. Data only, no limits chosen.

For each model (results/<model>/benchmark.json and correctness-extended.json):

 1. Example limits. For each (max mean KL, min top-1) pair in LIMITS, the
    recommender's pick is checked against an independent pick worked out from
    the raw numbers: the fastest setup that has both a speed and a correctness
    result and is inside both limits (the reference counts as KL 0, top-1 1).
 2. Leave one model out. Limits are taken from the *other* models' llama.cpp
    Q8 results (their median, and their strictest value) and applied to the
    held-out model: would limits tuned on other models accept its Q8?

Writes docs/figures/recommender_eval.json and prints a summary.
Usage: python scripts/recommend_eval.py
"""
import json
import math
from pathlib import Path

import benchmark as b
import numpy as np
from recommend import recommend

MODELS = [("Qwen/Qwen2.5-0.5B-Instruct", "Qwen2.5-0.5B"),
          ("HuggingFaceTB/SmolLM2-360M-Instruct", "SmolLM2-360M"),
          ("ibm-granite/granite-4.0-350m", "Granite-4.0-350M"),
          ("EleutherAI/pythia-410m", "Pythia-410M"),
          ("openai-community/gpt2-medium", "GPT-2-Medium")]
# Example limits only (max mean KL, min top-1); none of them is a recommendation.
LIMITS = [(0.0, 1.0), (1e-3, 0.95), (0.005, 0.9), (0.01, 0.9), (0.03, 0.85),
          (math.inf, 0.0)]
OUT = Path("docs/figures/recommender_eval.json")


def load(model_id, bench_file="benchmark.json"):
    b.use_model(model_id, "")
    folder = b.results_dir()
    bench = json.loads((folder / bench_file).read_text(encoding="utf-8"))
    corr = json.loads((folder / "correctness-extended.json").read_text(encoding="utf-8"))
    return bench, corr


def expected_pick(bench, corr, max_kl, min_top1):
    """The right answer, worked out directly from the raw numbers."""
    speed = {r["config"]: r["tokens_per_s"] for r in bench["results"]}
    quality = {r["config"]: (r["mean_kl"], r["top1"]) for r in corr["results"]}
    quality[corr["reference"]] = (0.0, 1.0)
    inside = [c for c, (kl, t1) in quality.items()
              if c in speed and kl <= max_kl and t1 >= min_top1]
    return max(inside, key=lambda c: speed[c]) if inside else None


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench-file", default="benchmark.json",
                        help="speed file per model; benchmark-variants.json also covers "
                             "the extra GGUF setups (models without it are skipped)")
    args = parser.parse_args()
    out_path = OUT if args.bench_file == "benchmark.json" else \
        OUT.with_name(f"recommender_eval_{Path(args.bench_file).stem.removeprefix('benchmark-')}.json")
    data = {}
    for model_id, short in MODELS:
        b.use_model(model_id, "")
        if not (b.results_dir() / args.bench_file).exists():
            print(f"skip {short}: no {args.bench_file}")
            continue
        data[short] = load(model_id, args.bench_file)
    result = {"limits": [list(lim) for lim in LIMITS], "picks": {}, "agree": True,
              "leave_one_out": {}}
    for short, (bench, corr) in data.items():
        rows = []
        for max_kl, min_top1 in LIMITS:
            r = recommend(bench, corr, max_kl, min_top1)
            got = r["passed"][0][0] if r["passed"] else None
            want = expected_pick(bench, corr, max_kl, min_top1)
            rows.append({"max_mean_kl": max_kl, "min_top1": min_top1, "pick": got,
                         "expected": want, "agree": got == want, "tied": r["tied"]})
            result["agree"] &= got == want
        result["picks"][short] = rows
    q8 = {s: next(r for r in corr["results"] if r["config"] == "llama.cpp q8 cpu")
          for s, (_, corr) in data.items()}
    for held_out, (bench, corr) in data.items():
        others = [q8[s] for s in data if s != held_out]
        policies = {"median of others": (float(np.median([o["mean_kl"] for o in others])),
                                         float(np.median([o["top1"] for o in others]))),
                    "strictest of others": (min(o["mean_kl"] for o in others),
                                            max(o["top1"] for o in others))}
        out = {}
        for name, (max_kl, min_top1) in policies.items():
            r = recommend(bench, corr, max_kl, min_top1)
            out[name] = {"max_mean_kl": max_kl, "min_top1": min_top1,
                         "pick": r["passed"][0][0] if r["passed"] else None,
                         "q8_passes": any(c == "llama.cpp q8 cpu" for c, _, _ in r["passed"]),
                         "q8": {"mean_kl": q8[held_out]["mean_kl"],
                                "top1": q8[held_out]["top1"]}}
        result["leave_one_out"][held_out] = out
    out_path.write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    print(f"recommender agrees with the raw-data pick in every case: {result['agree']}")
    for short, rows in result["picks"].items():
        print(f"  {short:<18}" + "  ".join(f"[KL<={r['max_mean_kl']:g}, top1>={r['min_top1']:g}]"
                                          f" {r['pick']}" for r in rows))
    for short, out in result["leave_one_out"].items():
        print(f"  leave out {short:<18}" + "  ".join(
            f"{name}: KL<={v['max_mean_kl']:.4f}, top1>={v['min_top1']:.2f} -> {v['pick']}"
            f" (Q8 {'passes' if v['q8_passes'] else 'fails'})" for name, v in out.items()))
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
