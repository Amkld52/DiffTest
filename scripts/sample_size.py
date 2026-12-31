"""How many prompts are enough? Subsampling the saved 129-prompt runs.

For each sample size n (10 ... 129) it draws DRAWS random subsets of n prompts
(without replacement; the same prompt ids for every model, so model
comparisons stay paired) and measures:

  rel_ci_width   width of the 95% bootstrap CI of llama.cpp Q8's mean KL,
                 divided by that mean (median over draws). 0.5 means the
                 interval spans half the mean.
  q8_vs_bf16     share of draws where Q8 and bf16 keep the order they have
                 on all 129 prompts (Q8 worse than bf16, or better on Pythia).
  pair_order     for every pair of models, share of draws where their Q8 mean
                 KLs keep the full-sample order.
  top1_ci_width  width of the 95% CI of Q8's top-1 agreement (median).

"Stable" (a stated choice, change STABLE_* to explore others): an order is
stable at n when at least 95% of draws keep it; a mean is precise enough when
the median relative CI width is at most 0.5 (about +-25%).

The llama.cpp Q8 setup of each model is benchmark.analysis_config(model): for
Qwen2.5-0.5B the Q8_0 file made here from the HF weights. Qwen's official Q8_0
file (different weights) is measured on the same subsets and kept apart under
"qwen_official", for comparison; it is not in the model pairs.

No model is loaded. Writes docs/figures/sample_size.json and
docs/figures/sample-size.svg.

Usage: python scripts/sample_size.py
"""
import json
from pathlib import Path

import benchmark as b
import numpy as np
from collect_runs import run_dir
from correctness import kl

from difftest.bench import bootstrap_ci
from difftest.collect import load_run

MODELS = [("Qwen/Qwen2.5-0.5B-Instruct", "Qwen2.5-0.5B"),
          ("HuggingFaceTB/SmolLM2-360M-Instruct", "SmolLM2-360M"),
          ("ibm-granite/granite-4.0-350m", "Granite-4.0-350M"),
          ("EleutherAI/pythia-410m", "Pythia-410M"),
          ("openai-community/gpt2-medium", "GPT-2-Medium")]
SIZES = [10, 15, 20, 30, 40, 60, 80, 100, 129]
DRAWS = 300           # random subsets per size
CI_RESAMPLES = 2000   # bootstrap resamples inside each subset (fewer than the
                      # 10,000 used elsewhere, to keep this fast)
STABLE_SHARE = 0.95
STABLE_REL_WIDTH = 0.5
OUT = Path("docs/figures")


def per_prompt(model_id, setup):
    """(KL per prompt, top-1 agreement per prompt) vs HF fp32, or None."""
    b.use_model(model_id, "")
    if not (run_dir(setup, "extended") / "run.json").exists():
        return None
    ref = load_run(run_dir("hf fp32 cpu", "extended"))
    run = load_run(run_dir(setup, "extended"))
    kls, top1 = [], []
    for r, o in zip(ref.records, run.records):
        la, lb = r.logits, o.logits
        kls.append(kl(la, lb))
        top1.append(float(np.argmax(la) == np.argmax(lb)))
    return np.asarray(kls), np.asarray(top1)


def smallest_stable(sizes, values, ok):
    """The smallest n from which every larger n also passes `ok`."""
    best = None
    for n, v in reversed(list(zip(sizes, values))):
        if not ok(v):
            break
        best = n
    return best


def main(out=OUT):
    """Write sample_size.json and sample-size.svg into `out`."""
    rng = np.random.default_rng(0)
    names = [s for _, s in MODELS]
    q8 = {s: per_prompt(m, b.analysis_config(m)) for m, s in MODELS}
    bf16 = {s: per_prompt(m, "hf bf16 cpu") for m, s in MODELS}
    # Official Q8_0 of a model whose analysis uses a self-converted file,
    # under "<model> official"; it shares that model's bf16 run.
    official = [s for m, s in MODELS if b.analysis_config(m) != "llama.cpp q8 cpu"]
    for s in official:
        model_id = next(m for m, short in MODELS if short == s)
        q8[f"{s} official"] = per_prompt(model_id, "llama.cpp q8 cpu")
        bf16[f"{s} official"] = bf16[s]
    measured = names + [f"{s} official" for s in official]
    n_all = len(q8[names[0]][0])
    full_mean = {s: float(q8[s][0].mean()) for s in measured}
    q8_worse = {s: (full_mean[s] > float(bf16[s][0].mean())) if bf16[s] is not None else None
                for s in measured}
    pairs = [(a, c) for i, a in enumerate(names) for c in names[i + 1:]]
    result = {"sizes": SIZES, "draws": DRAWS, "stable_share": STABLE_SHARE,
              "stable_rel_width": STABLE_REL_WIDTH, "models": {}, "pairs": {},
              "q8_setup": {s: b.analysis_config(m) for m, s in MODELS}, "qwen_official": {}}
    stats = {s: {"rel_ci_width": [], "top1_ci_width": [], "q8_vs_bf16": []} for s in measured}
    # the official Qwen file against every other model, kept apart from `pairs`
    official_pairs = [(f"{s} official", c) for s in official for c in names if c != s]
    pair_share = {f"{a} vs {c}": [] for a, c in pairs + official_pairs}
    for n in SIZES:
        draws = 1 if n >= n_all else DRAWS
        subsets = [np.arange(n_all) if n >= n_all else rng.choice(n_all, n, replace=False)
                   for _ in range(draws)]
        for s in measured:
            k, t = q8[s]
            widths, twidths, order = [], [], []
            for idx in subsets:
                lo, hi = bootstrap_ci(k[idx], resamples=CI_RESAMPLES)
                widths.append((hi - lo) / k[idx].mean())
                tlo, thi = bootstrap_ci(t[idx], resamples=CI_RESAMPLES)
                twidths.append(thi - tlo)
                if bf16[s] is not None:
                    order.append((k[idx].mean() > bf16[s][0][idx].mean()) == q8_worse[s])
            stats[s]["rel_ci_width"].append(float(np.median(widths)))
            stats[s]["top1_ci_width"].append(float(np.median(twidths)))
            stats[s]["q8_vs_bf16"].append(float(np.mean(order)) if order else None)
        for a, c in pairs + official_pairs:
            full = full_mean[a] > full_mean[c]
            keep = [(q8[a][0][idx].mean() > q8[c][0][idx].mean()) == full for idx in subsets]
            pair_share[f"{a} vs {c}"].append(float(np.mean(keep)))
    for s in measured:
        st = stats[s]
        where = result["models"] if s in names else result["qwen_official"]
        where[s.removesuffix(" official")] = {
            **st, "full_mean_kl": full_mean[s],
            "n_precise_mean": smallest_stable(SIZES, st["rel_ci_width"],
                                              lambda v: v <= STABLE_REL_WIDTH),
            "n_stable_q8_vs_bf16": (smallest_stable(SIZES, st["q8_vs_bf16"],
                                                    lambda v: v >= STABLE_SHARE)
                                    if bf16[s] is not None else None)}
    result["qwen_official_pairs"] = {}
    for key, shares in pair_share.items():
        where = result["qwen_official_pairs"] if " official vs " in key else result["pairs"]
        where[key.replace(" official", "")] = {"share_same_order": shares,
                                "n_stable": smallest_stable(SIZES, shares,
                                                            lambda v: v >= STABLE_SHARE)}
    out.mkdir(parents=True, exist_ok=True)
    (out / "sample_size.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    (out / "sample-size.svg").write_text(figure(result, names), encoding="utf-8")
    for s in names:
        m = result["models"][s]
        print(f"{s:<18} rel CI width {[round(v, 2) for v in m['rel_ci_width']]} "
              f"precise from n={m['n_precise_mean']}  Q8-vs-bf16 stable from "
              f"n={m['n_stable_q8_vs_bf16']}")
    for key, v in result["pairs"].items():
        print(f"{key:<36} same order {[round(x, 2) for x in v['share_same_order']]} "
              f"stable from n={v['n_stable']}")
    print(f"saved {out}/sample_size.json and sample-size.svg")


def figure(result, names):
    """Relative CI width of Q8 mean KL against the number of prompts."""
    from html import escape

    from results_figures import LogAxis, paint, q8_note, svg_open
    slots = ["s1", "s2", "s3", "s4", "s5"]
    width, left, right, top, bottom = 760, 70, 150, 76, 60
    height = 436
    sizes = result["sizes"]
    xs = LogAxis(1, 3, left, width - right)       # 10 .. 1000 prompts, log
    ymax = 1.25
    out = svg_open(width, height, "How precise is the mean? 95% CI width / mean, "
                   "llama.cpp Q8 KL", "Relative width of the 95% confidence interval of "
                   "llama.cpp Q8 mean KL against the number of prompts, five models")
    q8_note(out, width, 62)

    def y(v):
        return top + (height - top - bottom) * (1 - min(v, ymax) / ymax)

    for v in [0, 0.25, 0.5, 0.75, 1.0, 1.25]:
        out.append(f'<line x1="{left}" x2="{width - right}" y1="{y(v):.1f}" y2="{y(v):.1f}" '
                   f'{paint("k", "grid")} stroke-width="1"/>')
        out.append(f'<text x="{left - 8}" y="{y(v) + 4:.1f}" text-anchor="end" '
                   f'{paint("f", "ink2")}>{v:.2f}</text>')
    for n in sizes:
        out.append(f'<text x="{xs(n):.1f}" y="{height - bottom + 16}" text-anchor="middle" '
                   f'font-size="11" {paint("f", "ink2")}>{n}</text>')
    out.append(f'<text x="{left + (width - left - right) / 2}" y="{height - 16}" '
               f'text-anchor="middle" {paint("f", "ink2")}>number of prompts (log scale); '
               f'median over {result["draws"]} random subsets</text>')
    out.append(f'<text x="16" y="44" {paint("f", "ink2")}>lower = more precise; '
               "0.5 means the 95% interval spans half the mean (the precision "
               "criterion used here)</text>")
    out.append(f'<text x="18" y="{top + (height - top - bottom) / 2:.1f}" text-anchor="middle" '
               f'transform="rotate(-90 18 {top + (height - top - bottom) / 2:.1f})" '
               f'{paint("f", "ink2")}>CI width / mean</text>')
    ends = []
    for i, s in enumerate(names):
        vals = result["models"][s]["rel_ci_width"]
        path = " ".join(f"{'M' if j == 0 else 'L'}{xs(n):.1f},{y(v):.1f}"
                        for j, (n, v) in enumerate(zip(sizes, vals)))
        tip = f"{s}: " + ", ".join(f"n={n}: {v:.2f}" for n, v in zip(sizes, vals))
        out.append(f"<g><title>{escape(tip)}</title><path d=\"{path}\" fill=\"none\" "
                   f'{paint("k", slots[i])} stroke-width="2"/></g>')
        ends.append([y(vals[-1]) + 4, s, slots[i]])
    ends.sort()
    for j in range(1, len(ends)):
        ends[j][0] = max(ends[j][0], ends[j - 1][0] + 13)
    for ly, s, slot in ends:
        out.append(f'<circle cx="{xs(sizes[-1]) + 10:.1f}" cy="{ly - 4:.1f}" r="4" '
                   f'{paint("f", slot)}/>')
        out.append(f'<text x="{xs(sizes[-1]) + 18:.1f}" y="{ly:.1f}" font-size="11" '
                   f'{paint("f", "ink2")}>{escape(s)}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    main()
