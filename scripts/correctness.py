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

Usage: python scripts/collect_runs.py    (once, loads the models)
       python scripts/correctness.py     (any number of times, seconds)
"""
import argparse
import json
import sys

import benchmark as b
import numpy as np
from collect_runs import run_dir

from difftest.collect import load_run

REFERENCE = "hf fp32 cpu"  # default; --reference "hf fp32 cuda" for models too big for CPU RAM


def kl(ref_logits, logits):
    """KL(reference || other) between the two softmax distributions."""
    def log_softmax(x):
        x = x.astype(np.float64)
        x = x - x.max()
        return x - np.log(np.exp(x).sum())
    lp, lq = log_softmax(ref_logits), log_softmax(logits)
    return float(np.sum(np.exp(lp) * (lp - lq)))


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
    return {"mean_kl": float(np.mean(kls)), "max_kl": float(np.max(kls)),
            "top1": float(np.mean(top1)), "token_match": float(np.mean(match))}


def main():
    parser = argparse.ArgumentParser()
    b.add_model_args(parser)
    parser.add_argument("--reference", default=REFERENCE,
                        help="configuration the others are compared with (HF fp32)")
    args = parser.parse_args()
    b.use_model(args.model, args.gguf)
    reference = args.reference
    try:
        ref = load_run(run_dir(reference))
    except FileNotFoundError:
        sys.exit(f"no saved reference run: python scripts/collect_runs.py "
                 f'--only "{reference}"')
    results = []
    for label in b.CONFIGS:
        if label == reference:
            continue
        try:
            run = load_run(run_dir(label))
        except FileNotFoundError:
            print(f"skip {label}: no saved run")
            continue
        results.append({"config": label, **compare(ref, run),
                        "model_version": run.info["model_version"]})

    n_new = ref.info["meta"]["max_new_tokens"]
    print(f"vs {reference} | {b.MODEL} | {len(ref.records)} prompts | {n_new} new tokens")
    print(f"{'config':<22}{'mean KL':>10}{'max KL':>10}{'top-1':>8}{'tok match':>11}")
    for r in results:
        print(f"{r['config']:<22}{r['mean_kl']:>10.4f}{r['max_kl']:>10.4f}"
              f"{r['top1']:>8.2f}{r['token_match']:>11.2f}")

    out_path = b.results_dir() / "correctness.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"model": b.MODEL, "reference": reference,
                   "reference_version": ref.info["model_version"],
                   "prompts": len(ref.records), "new_tokens": n_new,
                   "results": results}, f, indent=2)
    print(f"\nsaved {out_path}")


if __name__ == "__main__":
    main()
