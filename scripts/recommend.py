"""Recommend the fastest configuration that stays correct enough.

Reads results/benchmark.json (speed, from benchmark.py) and
results/correctness.json (closeness to the reference, from correctness.py).
A configuration passes when it stays inside every limit you give; among those
that pass, the one with the most generated tokens per second wins.

The limits have no defaults on purpose: choosing them is the job of the noise
thresholds (Person B). Example with made-up limits:
  python scripts/recommend.py --max-mean-kl 0.05 --min-top1 0.9
"""
import argparse
import json
import sys


def load(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        sys.exit(f"missing {path}: run the script that writes it first")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-mean-kl", type=float, required=True,
                        help="largest allowed mean KL vs the reference")
    parser.add_argument("--min-top1", type=float, required=True,
                        help="smallest allowed top-1 agreement (0-1)")
    parser.add_argument("--min-token-match", type=float, default=None,
                        help="optional: smallest allowed token match (0-1)")
    args = parser.parse_args()

    bench = load("results/benchmark.json")
    corr = load("results/correctness.json")
    if bench["model"] != corr["model"]:
        sys.exit(f"model mismatch: benchmark {bench['model']} vs "
                 f"correctness {corr['model']}")
    speed = {r["config"]: r for r in bench["results"]}
    # The reference is correct by definition (it is what we compare against).
    quality = {r["config"]: r for r in corr["results"]}
    quality[corr["reference"]] = {"config": corr["reference"], "mean_kl": 0.0,
                                  "max_kl": 0.0, "top1": 1.0, "token_match": 1.0}

    passed, failed = [], []
    for config, q in quality.items():
        if config not in speed:
            failed.append((config, "no benchmark result"))
            continue
        reasons = []
        if q["mean_kl"] > args.max_mean_kl:
            reasons.append(f"mean KL {q['mean_kl']:.4f} > {args.max_mean_kl}")
        if q["top1"] < args.min_top1:
            reasons.append(f"top-1 {q['top1']:.2f} < {args.min_top1}")
        if args.min_token_match is not None and q["token_match"] < args.min_token_match:
            reasons.append(f"token match {q['token_match']:.2f} < {args.min_token_match}")
        if reasons:
            failed.append((config, "; ".join(reasons)))
        else:
            passed.append((config, speed[config], q))

    passed.sort(key=lambda p: p[1]["tokens_per_s"], reverse=True)
    limits = f"mean KL <= {args.max_mean_kl}, top-1 >= {args.min_top1}"
    if args.min_token_match is not None:
        limits += f", token match >= {args.min_token_match}"
    print(f"{bench['model']} | reference: {corr['reference']} | limits: {limits}\n")

    if not passed:
        print("No configuration stays inside the limits.")
    else:
        best, s, q = passed[0]
        print(f"Recommended: {best}")
        print(f"  {s['tokens_per_s']} tokens/s, mean KL {q['mean_kl']:.4f}, "
              f"top-1 {q['top1']:.2f}, token match {q['token_match']:.2f}")
        print("  Reason: fastest of the configurations inside every limit.")
        # Speed varies a little from run to run, so a small lead is not a
        # real difference. Name the runners-up that are almost as fast.
        close = [c for c, s2, _ in passed[1:]
                 if s2["tokens_per_s"] >= 0.95 * s["tokens_per_s"]]
        if close:
            print(f"  Note: within 5% of it (effectively tied): {', '.join(close)}")
        print()
        print("Passed (fastest first):")
        for config, s, q in passed:
            print(f"  {config:<22}{s['tokens_per_s']:>8} tok/s  "
                  f"mean KL {q['mean_kl']:.4f}  top-1 {q['top1']:.2f}")
    if failed:
        print("\nFailed:")
        for config, why in failed:
            print(f"  {config:<22}{why}")
    print(f"\nSpeed measured on: {bench['machine'].get('gpu') or 'CPU only'}; "
          "speeds from another machine can rank differently.")


if __name__ == "__main__":
    main()
