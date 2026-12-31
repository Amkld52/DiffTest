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


def qwen_gap_tests():
    """Each tested cause of Qwen's 16-bit gap and what was measured."""
    t = read("qwen_16bit_gap.json")["tests"]
    rope, kv, pos = t["rope"], t["kv_cache"], t["position"]
    first, last = pos["kl_at_position"]["0"], pos["kl_at_position"][max(pos["kl_at_position"], key=int)]
    layers = t["layers"]["llama.cpp f16 cpu"]
    rows = [
        ["1 tokens", f"{t['tokens']['differing']} of {t['tokens']['prompts']} prompts differ"],
        ["2 tied embeddings", (f"GGUF token_embd = output: {t['tied']['token_embd_equals_output']}; "
                              f"max diff to HF embeddings {fmt(t['tied']['max_abs_diff_token_embd_vs_hf'])}")],
        ["3 logits and softmax", (f"llama.cpp logits vs the same hidden state through HF's fp32 head: "
                                 f"mean KL {fmt(t['logits']['kl_llama_vs_recomputed']['mean'])}; "
                                 f"gap to HF stays {fmt(t['logits']['kl_hf_vs_recomputed_from_llama_hidden']['mean'])}")],
        ["4 RoPE / context", (f"GGUF base {fmt(rope['gguf']['rope_freq_base'])}, HF {fmt(rope['hf']['rope_theta'])}; "
                             f"scaling {rope['gguf']['rope_scaling_type']} / {rope['hf']['rope_scaling']}; "
                             f"context {rope['gguf']['context_length']} / {rope['hf']['max_position_embeddings']} "
                             f"(longest prompt {rope['longest_prompt_tokens']} tokens)")],
        ["5 vocab / logit bias", (f"rows {t['vocab']['hf_vocab_rows']}, output bias tensors in GGUF: "
                                 f"{len(t['vocab']['gguf_output_bias_tensors'])}")],
        ["6 position", (f"mean KL at position 0: {fmt(first['mean'])} (n={first['n']}); "
                       f"at the last position measured: {fmt(last['mean'])} (n={last['n']})")],
        ["7 KV cache f32", (f"mean KL {fmt(kv['f16 cache (default)']['mean'])} (f16 cache) vs "
                           f"{fmt(kv['f32 cache']['mean'])} (f32 cache)")],
        ["8 layers", (f"rel. L2 at layer 0: {fmt(layers['0'])}, layer 1: {fmt(layers['1'])}, "
                     f"after final norm: {fmt(layers[max(layers, key=int)])}")],
        ["9 f16 matmul inputs (simulated in HF)",
         (f"mean KL {fmt(t['f16_inputs']['kl_hf_vs_hf_with_f16_linear_inputs']['mean'])} "
         f"(largest input {fmt(t['f16_inputs']['largest_abs_linear_input'])})")],
        ["10 weights", (f"{len(t['weights']['differing'])} of {t['weights']['compared']} tensors differ from HF; "
                       f"largest difference {fmt(t['weights']['largest_diff'])}")],
        ["11 HF with the GGUF's weights",
         (f"vs llama.cpp F16: mean KL {fmt(t['swap']['kl_hf_with_gguf_weights_vs_llama_f16']['mean'])}; "
         f"vs original HF: {fmt(t['swap']['kl_hf_vs_hf_with_gguf_weights']['mean'])}")],
    ]
    return table(["test", "measured (docs/figures/qwen_16bit_gap.json)"], rows)


def gguf_weight_check():
    """Norm tensors of every GGUF compared with the HF model's."""
    d = read("gguf_weight_check.json")
    rows = []
    for model, files in d.items():
        for path, r in files.items():
            if r.get("missing"):
                rows.append([model, Path(path).name, "missing", "", ""])
            else:
                rows.append([model, Path(path).name, r["norm_tensors"], r["differ"],
                             "same weights" if r["differ"] == 0 and not r["unmatched"]
                             else "DIFFERENT weights"])
    return table(["model", "GGUF file", "norm tensors", "differ from HF", "result"], rows)


def token_check_summary():
    """Mismatching prompts per tokenizer, all models."""
    d = read("token_check.json")
    rows = []
    for model, files in d["models"].items():
        for name, r in files.items():
            n = "missing" if r.get("missing") else f"{r['mismatches']} of {d['prompts']}"
            rows.append([model, name, n])
    return table(["model", "tokenizer compared with HF", "prompts that differ"], rows)


def token_check_details():
    """The exact prompts that differ (all of them for files with few; a
    summary for files where every prompt differs)."""
    d = read("token_check.json")
    rows = []
    for model, files in d["models"].items():
        for name, r in files.items():
            found = r.get("prompts", [])
            if not found:
                continue
            if len(found) <= 5:
                for m in found:
                    i = m["first_difference"]
                    rows.append([model, name, repr(m["prompt"]), i,
                                 f"HF {m['reference_ids'][i:i + 3]} vs {m['other_ids'][i:i + 3]}"])
            else:
                at = sorted({m["first_difference"] for m in found})
                rows.append([model, name, f"all {len(found)} prompts",
                             f"positions {at[:5]}", "see docs/figures/token_check.json"])
    return table(["model", "tokenizer", "prompt", "first differing token",
                  "ids from there (HF vs other)"], rows)


def model_files():
    """The published size and SHA-256 of every GGUF in the manifest."""
    rows = [[e["repo"], e["file"], e["revision"][:7], e["size"], e["sha256"][:16] + "…"]
            for e in read("model_files.json")]
    return table(["repo", "file", "commit", "bytes", "SHA-256 (start)"], rows)


TABLES = {"model_files": model_files, "token_check_summary": token_check_summary, "token_check_details": token_check_details,
          "q8_analysis": q8_analysis, "q8_ranks": q8_ranks, "q8_excess": q8_excess,
          "qwen_gap_tests": qwen_gap_tests, "gguf_weight_check": gguf_weight_check}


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
