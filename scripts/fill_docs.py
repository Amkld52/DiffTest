"""Fill the generated tables in the docs from the committed result files.

A doc marks each generated block like this:

    <!-- table: q8_analysis -->
    (this part is replaced)
    <!-- /table -->

NAME must be a function in TABLES below. Each function reads only files in
docs/figures/ (committed, so this works from a fresh clone) and returns
markdown. No number in these blocks is typed by hand.

Usage: python scripts/fill_docs.py           rewrite the blocks in DOCS
       python scripts/fill_docs.py --check   exit 1 if any block is out of date
"""
import argparse
import json
import re
import sys
from pathlib import Path

FIGURES = Path("docs/figures")
DOCS = sorted(Path("docs").glob("*.md")) + [Path("README.md")]
BLOCK = re.compile(r"(<!-- table: (\w+) -->\n)(.*?)(<!-- /table -->)", re.DOTALL)


def read(name):
    return json.loads((FIGURES / name).read_text(encoding="utf-8"))


def fmt(v, digits=3):
    """Short, readable number: 3 significant figures, '-' for missing."""
    if v is None:
        return "–"
    return f"{v:.{digits}g}"


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- tables

def q8_analysis():
    """Weight and activation statistics next to llama.cpp's measured KL."""
    d = read("q8_error_analysis.json")["models"]
    header = ["model", "weight rel. error (Q8_0 sim.)", "block max/mean", "block max/mean p99",
              "weight kurtosis (median / max)", "activation max/mean (median / p99)",
              "activation kurtosis (median)", "llama.cpp 16-bit KL", "llama.cpp Q8_0 KL"]
    rows = [[m, fmt(v["rel_error"]), fmt(v["block_ratio_mean"]), fmt(v["block_ratio_p99"]),
             f"{fmt(v['kurtosis_median'])} / {fmt(v['kurtosis_max'])}",
             f"{fmt(v['act_ratio_median'])} / {fmt(v['act_ratio_p99'])}",
             fmt(v["act_kurtosis_median"]), fmt(v["f16_mean_kl"]), fmt(v["q8_mean_kl"])]
            for m, v in d.items()]
    return table(header, rows)


def q8_ranks():
    """Each statistic's rank order of the models next to the Q8 KL order."""
    d = read("q8_error_analysis.json")["models"]
    stats = [("q8_mean_kl", "llama.cpp Q8_0 KL"), ("f16_mean_kl", "llama.cpp 16-bit KL"),
             ("rel_error", "weight rel. error"), ("block_ratio_mean", "block max/mean"),
             ("kurtosis_median", "weight kurtosis"), ("act_ratio_median", "activation max/mean"),
             ("act_kurtosis_median", "activation kurtosis")]
    rows = []
    for key, label in stats:
        have = [(m, v[key]) for m, v in d.items() if v[key] is not None]
        order = " > ".join(m for m, _ in sorted(have, key=lambda x: -x[1]))
        rows.append([label, order])
    return table(["statistic", "models, highest first"], rows)


def q8_excess():
    """How much llama.cpp Q8_0 adds on top of llama.cpp's own 16-bit file."""
    d = read("q8_error_analysis.json")["models"]
    rows = []
    for m, v in d.items():
        f16, q8 = v["f16_mean_kl"], v["q8_mean_kl"]
        rows.append([m, fmt(f16), fmt(q8), fmt(None if f16 is None else q8 - f16),
                     fmt(None if f16 is None else f16 / q8, 2)])
    return table(["model", "llama.cpp 16-bit KL", "llama.cpp Q8_0 KL",
                  "Q8_0 minus 16-bit", "share of Q8_0 KL already in 16-bit"], rows)


TABLES = {"q8_analysis": q8_analysis, "q8_ranks": q8_ranks, "q8_excess": q8_excess}


def fill(text):
    """The doc text with every marked block regenerated."""
    def replace(m):
        name = m.group(2)
        if name not in TABLES:
            raise KeyError(f"unknown table '{name}' (known: {', '.join(TABLES)})")
        return m.group(1) + TABLES[name]() + m.group(4)
    return BLOCK.sub(replace, text)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true",
                        help="only report docs whose tables are out of date (exit 1)")
    args = parser.parse_args()
    stale = []
    for doc in DOCS:
        text = doc.read_text(encoding="utf-8")
        new = fill(text)
        if new != text:
            stale.append(str(doc))
            if not args.check:
                doc.write_text(new, encoding="utf-8")
    if args.check and stale:
        sys.exit("tables out of date in: " + ", ".join(stale) +
                 " (run python scripts/fill_docs.py)")
    print("up to date" if not stale else "updated: " + ", ".join(stale))


if __name__ == "__main__":
    main()
