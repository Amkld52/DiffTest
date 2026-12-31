"""How close does each configuration stay to the reference? (from saved runs)

Reads the runs saved by collect_runs.py, so no model is loaded here. The
reference is HF fp32 on CPU. For every other saved configuration and the 21
category prompts we measure:
  mean_kl / max_kl   KL divergence of the next-token distribution (0 = same)
  top1               share of prompts where the most likely next token agrees
  token_match        share of generated tokens (16 per prompt) that match
Saved to results/<model>/correctness.json, which recommend.py combines
with results/<model>/benchmark.json. These small metric helpers will move to
difftest.metrics once Person B's package has them.

Each mean also gets a 95% bootstrap confidence interval (over prompts), and
every result has a per-category breakdown. --prompt-set extended reads
runs-extended/ and writes correctness-extended.json instead.

Usage: python scripts/collect_runs.py    (once, loads the models)
       python scripts/correctness.py     (any number of times, seconds)
       python scripts/correctness.py --prompt-set extended
"""
import argparse
import json
import sys

import benchmark as b
import numpy as np
from collect_runs import add_prompt_set_arg, run_dir, suffix

from difftest.bench import bootstrap_ci
from difftest.collect import load_run

REFERENCE = "hf fp32 cpu"  # default; --reference "hf fp32 cuda" for models too big for CPU RAM


def kl(ref_logits, logits):
    """KL(reference || other) between the two softmax distributions."""
    def log_softmax(x):
        x = x.astype(np.float64)
        x = x - x.max()
        return x - np.log(np.exp(x).sum())
    lp, lq = log_softmax(ref_logits), log_softmax(logits)
    return check_kl(float(np.sum(np.exp(lp) * (lp - lq))))


# KL is never negative. When two distributions agree to ~16 digits, float64
# rounding can still give a tiny negative number (about -1e-16). Below this
# value it is not rounding any more, so something is wrong with the inputs.
KL_ROUNDING = 1e-9


def check_kl(value):
    """0 for rounding-level negatives; an error for anything more negative."""
    if value <= -KL_ROUNDING:
        raise ValueError(f"negative KL {value:.3e}: too far below 0 to be rounding, "
                         "check the logits")
    return max(value, 0.0)


def token_match(a, b):
    """Matching positions divided by the longer length (1.0 if both empty)."""
    if not a and not b:
        return 1.0
    return sum(x == y for x, y in zip(a, b)) / max(len(a), len(b))


def compare(ref, other):
    """Correctness of one saved run against the reference run."""
    if [r.prompt for r in ref.records] != [r.prompt for r in other.records]:
        raise ValueError("the two runs used different prompts")
    if ref.info["meta"]["max_new_tokens"] != other.info["meta"]["max_new_tokens"]:
        raise ValueError("the two runs generated different numbers of tokens")
    kls, top1, match = [], [], []
    for ref_rec, rec in zip(ref.records, other.records):
        la, lb = ref_rec.logits, rec.logits
        kls.append(kl(la, lb))
        top1.append(int(np.argmax(la) == np.argmax(lb)))
        match.append(token_match(ref_rec.token_ids, rec.token_ids))
    result = summarise(kls, top1, match)
    # The same numbers for each prompt category on its own.
    categories = [r.category for r in ref.records]
    result["per_category"] = {}
    for cat in dict.fromkeys(categories):  # first-seen order, no repeats
        keep = [i for i, c in enumerate(categories) if c == cat]
        result["per_category"][cat] = summarise([kls[i] for i in keep],
                                                [top1[i] for i in keep],
                                                [match[i] for i in keep])
    return result


def summarise(kls, top1, match):
    """Means over prompts, with a 95% bootstrap interval for each mean."""
    return {"prompts": len(kls),
            "mean_kl": float(np.mean(kls)), "max_kl": float(np.max(kls)),
            "top1": float(np.mean(top1)), "token_match": float(np.mean(match)),
            "mean_kl_ci": bootstrap_ci(kls), "top1_ci": bootstrap_ci(top1),
            "token_match_ci": bootstrap_ci(match)}


def main():
    parser = argparse.ArgumentParser()
    b.add_model_args(parser)
    add_prompt_set_arg(parser)
    parser.add_argument("--reference", default=REFERENCE,
                        help="configuration the others are compared with (HF fp32)")
    args = parser.parse_args()
    b.use_model(args.model, args.gguf)
    reference = args.reference
    try:
        ref = load_run(run_dir(reference, args.prompt_set))
    except FileNotFoundError:
        sys.exit(f"no saved reference run: python scripts/collect_runs.py "
                 f'--only "{reference}" --prompt-set {args.prompt_set}')
    results = []
    for label in b.CONFIGS:
        if label == reference:
            continue
        try:
            run = load_run(run_dir(label, args.prompt_set))
        except FileNotFoundError:
            print(f"skip {label}: no saved run")
            continue
        results.append({"config": label, **compare(ref, run),
                        "model_version": run.info["model_version"]})

    n_new = ref.info["meta"]["max_new_tokens"]
    print(f"vs {reference} | {b.MODEL} | {len(ref.records)} prompts | {n_new} new tokens")
    print(f"{'config':<22}{'mean KL [95% CI]':>26}{'max KL':>9}{'top-1 [95% CI]':>22}"
          f"{'tok match':>11}")
    for r in results:
        kl_ci, t1_ci = r["mean_kl_ci"], r["top1_ci"]
        print(f"{r['config']:<22}{r['mean_kl']:>8.4f} [{kl_ci[0]:.4f}, {kl_ci[1]:.4f}]"
              f"{r['max_kl']:>9.4f}{r['top1']:>8.2f} [{t1_ci[0]:.2f}, {t1_ci[1]:.2f}]"
              f"{r['token_match']:>11.2f}")
        for cat, c in r["per_category"].items():
            print(f"    {cat:<10}n={c['prompts']:<4}mean KL {c['mean_kl']:.4f} "
                  f"[{c['mean_kl_ci'][0]:.4f}, {c['mean_kl_ci'][1]:.4f}]  "
                  f"top-1 {c['top1']:.2f} [{c['top1_ci'][0]:.2f}, {c['top1_ci'][1]:.2f}]")

    out_path = b.results_dir() / f"correctness{suffix(args.prompt_set)}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"model": b.MODEL, "reference": reference,
                   "reference_version": ref.info["model_version"],
                   "prompt_set": args.prompt_set,
                   "prompts": len(ref.records), "new_tokens": n_new,
                   "results": results}, f, indent=2)
    print(f"\nsaved {out_path}")


if __name__ == "__main__":
    main()
