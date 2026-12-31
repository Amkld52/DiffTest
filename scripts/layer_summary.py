"""Summarise layer-comparison CSVs from compare_layers.py side by side.

For each CSV: the mean relative L2 difference over prompts, per category
and overall, for the hidden layers (key 1 up to, not including, the last
key, which is after the final norm), plus where along the depth it peaks.

Usage: python scripts/layer_summary.py results/layer_compare.csv \\
           results/layer_compare_0.5b_bf16.csv results/layer_compare_1.5b_bf16.csv
"""
import csv
import sys
from collections import defaultdict

import numpy as np


def summarise(path):
    """{category: mean rel_l2 over hidden layers}, overall mean, peak layer."""
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    last = max(int(r["layer"]) for r in rows)
    hidden = [r for r in rows if 1 <= int(r["layer"]) < last]
    by_cat, by_layer = defaultdict(list), defaultdict(list)
    for r in hidden:
        by_cat[r["category"]].append(float(r["rel_l2"]))
        by_layer[int(r["layer"])].append(float(r["rel_l2"]))
    cats = {c: float(np.mean(v)) for c, v in by_cat.items()}
    layer_means = {k: float(np.mean(v)) for k, v in by_layer.items()}
    peak = max(layer_means, key=layer_means.get)
    overall = float(np.mean([float(r["rel_l2"]) for r in hidden]))
    return cats, overall, peak, last - 1


def main():
    paths = sys.argv[1:]
    if not paths:
        sys.exit(__doc__)
    results = {p: summarise(p) for p in paths}
    cats = list(next(iter(results.values()))[0])
    print("| file | layers | " + " | ".join(cats) + " | all | peak layer |")
    print("|---|---|" + "---|" * len(cats) + "---|---|")
    for p, (by_cat, overall, peak, n) in results.items():
        print(f"| {p} | 1-{n} | " + " | ".join(f"{by_cat[c]:.3f}" for c in cats)
              + f" | {overall:.3f} | {peak} |")


if __name__ == "__main__":
    main()
