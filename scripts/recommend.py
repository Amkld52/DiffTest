"""Recommend the fastest configuration that stays correct enough.

Reads results/<model>/benchmark.json (speed, from benchmark.py) and
results/<model>/correctness.json (closeness to the reference, from
correctness.py).
A configuration passes when it stays inside every limit you give; among those
that pass, the one with the most generated tokens per second wins. When
another passing configuration's speed cannot be told apart from the winner's
(their slowest-to-fastest ranges overlap over several runs), there is no
confident pick: all of them are reported as tied, fastest median first.
Speeds are only comparable within one benchmark session.

Official GGUF setups of models whose published GGUF holds different weights
from the HF model (benchmark.different_weights: Qwen2.5) are left out by
default, with that reason: they do not compare engines. Their numbers stay
in the labelled tables of docs/gguf_provenance.md. --include-different-weights
puts them back.

The limits have no defaults on purpose: choosing them is the job of the noise
thresholds (Person B). Example with made-up limits:
  python scripts/recommend.py --max-mean-kl 0.05 --min-top1 0.9
Add --prompt-set extended to use the 129-prompt correctness results.
"""
import argparse
import json
import math
import sys

import benchmark as b
from collect_runs import add_prompt_set_arg, suffix


def load(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        sys.exit(f"missing {path}: run the script that writes it first")


DIFFERENT_WEIGHTS_REASON = ("official GGUF holds different weights from the HF model "
                            "(docs/gguf_provenance.md); left out")


def recommend(bench, corr, max_mean_kl, min_top1, min_token_match=None,
              include_different_weights=False):
    """Decide, without printing. Returns a dict with:
      passed  [(config, speed row, quality row)], fastest first
      failed  [(config, reason)]
      tied    configs whose speed cannot be told apart from the winner's
      tie_rule  how "tied" was decided, in words
      confident False when `tied` is not empty: the speeds do not show which
                passing config is fastest, so no single one should be named
    """
    if bench["model"] != corr["model"]:
        raise ValueError(f"model mismatch: benchmark {bench['model']} vs "
                         f"correctness {corr['model']}")
    # A NaN limit would make every setup fail, even the reference.
    limits = [max_mean_kl, min_top1] + ([] if min_token_match is None else [min_token_match])
    if any(math.isnan(v) for v in limits):
        raise ValueError("a limit is NaN (not a number)")
    # Two rows for the same setup would silently keep only the last one.
    for name, rows in [("benchmark", bench["results"]), ("correctness", corr["results"])]:
        configs = [r["config"] for r in rows]
        repeated = sorted({c for c in configs if configs.count(c) > 1})
        if repeated:
            raise ValueError(f"{name} results list {', '.join(repeated)} more than once")
    speed = {r["config"]: r for r in bench["results"]}
    # The reference is correct by definition (it is what we compare against).
    quality = {r["config"]: r for r in corr["results"]}
    quality[corr["reference"]] = {"config": corr["reference"], "mean_kl": 0.0,
                                  "max_kl": 0.0, "top1": 1.0, "token_match": 1.0}

    passed, failed = [], []
    for config, q in quality.items():
        if not include_different_weights and b.different_weights(bench["model"], config):
            failed.append((config, DIFFERENT_WEIGHTS_REASON))
            continue
        if config not in speed:
            failed.append((config, "no benchmark result"))
            continue
        reasons = []
        # Written as "not inside the limit" so that NaN (from broken logits)
        # fails: NaN > x and NaN < x are both False.
        if not q["mean_kl"] <= max_mean_kl:
            reasons.append(f"mean KL {q['mean_kl']:.3g} > {max_mean_kl}")
        if not q["top1"] >= min_top1:
            reasons.append(f"top-1 {q['top1']:.3f} < {min_top1}")
        if min_token_match is not None and not q["token_match"] >= min_token_match:
            reasons.append(f"token match {q['token_match']:.3f} < {min_token_match}")
        if reasons:
            failed.append((config, "; ".join(reasons)))
        else:
            passed.append((config, speed[config], q))
    # A setup that was benchmarked but never checked must not vanish silently.
    failed += [(c, "no correctness result") for c in speed if c not in quality
               and (include_different_weights or not b.different_weights(bench["model"], c))]
    passed.sort(key=lambda p: p[1]["tokens_per_s"], reverse=True)

    # Speed varies from run to run, so a small lead may not be real. With 2+
    # runs (benchmark.py --runs N) two configs are tied when their
    # slowest-to-fastest ranges overlap; with one run we can only guess (5%).
    tied, tie_rule = [], None
    if passed:
        best = passed[0][1]
        runs = bench.get("runs", 1)
        if runs >= 2 and "tokens_per_s_min" in best:
            # A row measured once has no range: its single speed is its max.
            tied = [c for c, s, _ in passed[1:]
                    if s.get("tokens_per_s_max", s["tokens_per_s"]) >= best["tokens_per_s_min"]]
            tie_rule = f"speed ranges overlap over {runs} runs"
        else:
            tied = [c for c, s, _ in passed[1:]
                    if s["tokens_per_s"] >= 0.95 * best["tokens_per_s"]]
            tie_rule = "within 5% in a single run; use benchmark.py --runs 3"
    return {"passed": passed, "failed": failed, "tied": tied, "tie_rule": tie_rule,
            "confident": not tied}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-mean-kl", type=float, required=True,
                        help="largest allowed mean KL vs the reference")
    parser.add_argument("--min-top1", type=float, required=True,
                        help="smallest allowed top-1 agreement (0-1)")
    parser.add_argument("--min-token-match", type=float, default=None,
                        help="optional: smallest allowed token match (0-1)")
    b.add_model_args(parser)
    add_prompt_set_arg(parser)
    parser.add_argument("--bench-file", default="benchmark.json",
                        help="speed file in results/<model>/ (e.g. benchmark-variants.json)")
    parser.add_argument("--include-different-weights", action="store_true",
                        help="also consider official GGUF setups that hold different "
                             "weights from the HF model (left out by default)")
    args = parser.parse_args()
    b.use_model(args.model, args.gguf)

    bench = load(b.results_dir() / args.bench_file)
    corr = load(b.results_dir() / f"correctness{suffix(args.prompt_set)}.json")
    try:
        result = recommend(bench, corr, args.max_mean_kl, args.min_top1,
                           args.min_token_match, args.include_different_weights)
    except ValueError as err:
        sys.exit(str(err))

    limits = f"mean KL <= {args.max_mean_kl}, top-1 >= {args.min_top1}"
    if args.min_token_match is not None:
        limits += f", token match >= {args.min_token_match}"
    print(f"{bench['model']} | reference: {corr['reference']} | limits: {limits}\n")

    passed = result["passed"]
    if not passed:
        print("No configuration stays inside the limits.")
    else:
        best, s, q = passed[0]
        if result["confident"]:
            print(f"Recommended: {best}")
            print(f"  {s['tokens_per_s']} tokens/s, mean KL {q['mean_kl']:.4f}, "
                  f"top-1 {q['top1']:.2f}, token match {q['token_match']:.2f}")
            print("  Reason: fastest of the configurations inside every limit.")
        else:
            # Naming one winner would claim more than the speeds show.
            print("No confident pick: these configurations are inside every limit and "
                  f"their speeds cannot be told apart ({result['tie_rule']}):")
            print(f"  {', '.join([best] + result['tied'])}")
            print(f"  Fastest median: {best} ({s['tokens_per_s']} tokens/s). Choose among "
                  "them by correctness, or measure speed again on your own machine.")
        print("\nPassed (fastest first):")
        for config, s, q in passed:
            spread = (f" ({s['tokens_per_s_min']}-{s['tokens_per_s_max']})"
                      if "tokens_per_s_min" in s else "")
            print(f"  {config:<22}{s['tokens_per_s']:>8} tok/s{spread}  "
                  f"mean KL {q['mean_kl']:.4f}  top-1 {q['top1']:.2f}")
    if result["failed"]:
        print("\nFailed:")
        for config, why in result["failed"]:
            print(f"  {config:<22}{why}")
    print(f"\nSpeed measured on: {bench['machine'].get('gpu') or 'CPU only'}; "
          "speeds from another machine can rank differently.")


if __name__ == "__main__":
    main()
