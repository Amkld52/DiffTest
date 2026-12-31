"""Do the conclusions from 21 prompts hold on a bigger sample?

Reads the saved 129-prompt runs (collect_runs.py --prompt-set extended) and
scores every setup against the reference on three prompt groups:
  first 21   the original category prompts (p001-p021), as in the old results
  new 108    only the prompts added in extended_prompts.py (never seen before,
             so a fair check of what the 21 suggested)
  all 129    both together
Each number comes with a 95% bootstrap confidence interval over prompts.
Writes results/<model>/sample_compare.md (a small summary table).

Usage: python scripts/sample_compare.py
"""
import argparse

import benchmark as b
from collect_runs import add_prompt_set_arg, run_dir
from correctness import REFERENCE, compare

from difftest.collect import Run, load_run

N_OLD = 21  # p001-p021 are the original prompts in the extended set


def subset(run, keep):
    """The same run, with only the records whose index is in `keep`."""
    return Run(run.info, [r for i, r in enumerate(run.records) if i in keep])


def fmt(value, ci, digits):
    return f"{value:.{digits}f} [{ci[0]:.{digits}f}, {ci[1]:.{digits}f}]"


def main():
    parser = argparse.ArgumentParser()
    b.add_model_args(parser)
    add_prompt_set_arg(parser)
    parser.set_defaults(prompt_set="extended")
    args = parser.parse_args()
    b.use_model(args.model, args.gguf)

    ref = load_run(run_dir(REFERENCE, args.prompt_set))
    n = len(ref.records)
    groups = {f"first {N_OLD}": set(range(N_OLD)),
              f"new {n - N_OLD}": set(range(N_OLD, n)),
              f"all {n}": set(range(n))}
    lines = [f"# Sample size check: {b.MODEL}", "",
             (f"Reference: {REFERENCE}. 16 new tokens. Square brackets: 95% bootstrap "
              "confidence interval over prompts."), "",
             "| config | prompts | mean KL | top-1 | token match |",
             "|---|---|---|---|---|"]
    for label in b.CONFIGS:
        if label == REFERENCE:
            continue
        try:
            run = load_run(run_dir(label, args.prompt_set))
        except FileNotFoundError:
            continue
        for name, keep in groups.items():
            r = compare(subset(ref, keep), subset(run, keep))
            lines.append(f"| {label} | {name} | {fmt(r['mean_kl'], r['mean_kl_ci'], 4)} | "
                         f"{fmt(r['top1'], r['top1_ci'], 2)} | "
                         f"{fmt(r['token_match'], r['token_match_ci'], 2)} |")
    text = "\n".join(lines) + "\n"
    out = b.results_dir() / "sample_compare.md"
    out.write_text(text, encoding="utf-8")
    print(text)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
