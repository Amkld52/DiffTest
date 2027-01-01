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

def prompt_sets():
    """How many prompts each prompt set has, per category, counted from the
    prompt lists themselves (scripts/*_prompts.py, committed)."""
    sys.path.insert(0, str(Path(__file__).parent))
    from category_prompts import PROMPTS
    from extended_prompts import EXTENDED
    from varied_prompts import VARIED
    rows = []
    for name, prompts in [("extended (original 21 + 108)", PROMPTS + EXTENDED),
                          ("varied", VARIED)]:
        counts = {}
        for category, _ in prompts:
            counts[category] = counts.get(category, 0) + 1
        per_cat = ", ".join(f"{c} {n}" for c, n in counts.items())
        rows.append([name, len(prompts), per_cat])
    return table(["prompt set", "prompts", "per category"], rows)


def q8_analysis():
    """Weight and activation statistics next to llama.cpp's measured KL."""
    d = read("q8_error_analysis.json")["models"]
    header = ["model", "weight rel. error (Q8_0 sim.)", "block max/mean", "block max/mean p99",
              "weight kurtosis (median / max)", "activation max/mean (median / p99)",
              "activation kurtosis (median)", "llama.cpp 16-bit KL", "llama.cpp Q8_0 KL"]
    rows = [[analysis_name(m, v["q8_setup"]), fmt(v["rel_error"]), fmt(v["block_ratio_mean"]), fmt(v["block_ratio_p99"]),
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
        # the KL rows name the llama.cpp file each model used
        names = {m: analysis_name(m, v["q8_setup"]) if key.endswith("mean_kl") else m
                 for m, v in d.items()}
        rows.append([label, " > ".join(names[m] for m, _ in sorted(have, key=lambda x: -x[1]))])
    return table(["statistic", "models, highest first"], rows)


def q8_excess():
    """How much llama.cpp Q8_0 adds on top of llama.cpp's own 16-bit file."""
    d = read("q8_error_analysis.json")["models"]
    rows = []
    for m, v in d.items():
        f16, q8 = v["f16_mean_kl"], v["q8_mean_kl"]
        rows.append([analysis_name(m, v["q8_setup"]), fmt(f16), fmt(q8), fmt(None if f16 is None else q8 - f16),
                     fmt(None if f16 is None else f16 / q8, 2)])
    return table(["model", "llama.cpp 16-bit KL", "llama.cpp Q8_0 KL",
                  "Q8_0 minus 16-bit", "share of Q8_0 KL already in 16-bit"], rows)


def tensor_kind(name):
    """'attn_q.weight' for 'blk.3.attn_q.weight'; whole name otherwise."""
    parts = name.split(".")
    return ".".join(parts[2:]) if parts[0] == "blk" else name


ROUNDING = 1e-6  # relative L2 below this is float rounding, not a change of weights


def qwen_selfconv_files():
    """Every tensor of the official and the self-converted Qwen F16 vs HF."""
    d = read("qwen_selfconv_tensors.json")
    rows = []
    for f in d["files"]:
        beyond = sum(r.get("rel_l2", 0) > ROUNDING for r in f["tensors"])
        rows.append([Path(f["file"]).name, f["sha256"][:12], f["tensors_compared"],
                     f["identical"], f["differing"], beyond,
                     fmt(f["rel_l2_median"]), fmt(f["rel_l2_max"])])
    return table(["GGUF file", "SHA-256 (start)", "tensors compared",
                  "bit-identical to HF (after rounding to the file's type)", "not bit-identical",
                  f"relative L2 above {ROUNDING:g}", "median relative L2", "largest relative L2"], rows)


def qwen_selfconv_kinds():
    """The official Qwen F16 GGUF vs HF, by tensor kind."""
    d = read("qwen_selfconv_tensors.json")
    official = next(f for f in d["files"] if "selfconv" not in f["file"])
    kinds = {}
    for r in official["tensors"]:
        kinds.setdefault(tensor_kind(r["tensor"]), []).append(r["rel_l2"])
    rows = []
    for kind, rel in sorted(kinds.items()):
        rel = sorted(rel)
        rows.append([kind, len(rel), sum(v > ROUNDING for v in rel),
                     fmt(rel[len(rel) // 2]), fmt(rel[-1])])
    return table(["tensor", "count", f"relative L2 above {ROUNDING:g}",
                  "median relative L2", "largest relative L2"], rows)


RESCALING_NAMES = {"attn_q": "q: W_q * diag(attn_norm)", "attn_k": "k: W_k * diag(attn_norm)",
                   "attn_v": "v: W_v * diag(attn_norm)", "ffn_gate": "gate: W_gate * diag(ffn_norm)",
                   "v_to_o": "v -> o: W_o[:, head] @ W_v[kv head] * diag(attn_norm)",
                   "up_to_down": "up -> down: per channel i, norm(W_down[:, i]) * norm(W_up[i, :] * diag(ffn_norm))"}


def qwen_rescaling():
    """Rescaling-invariant products, official Qwen F16 vs HF, over all layers."""
    d = read("qwen_rescaling.json")
    rows = [[RESCALING_NAMES[k], fmt(v["median"]), fmt(v["min"]), fmt(v["max"])]
            for k, v in d["summary"].items()]
    return table(["product (unchanged by an equivalent rescaling)",
                  "median relative L2 over layers", "smallest", "largest"], rows)


def qwen_selfconv_scores():
    """Qwen on the 129 prompts: official vs self-converted F16 vs HF fp32."""
    rows = []
    by = {r["config"]: r for r in read("results_snapshot.json")["correctness"]
          ["Qwen/Qwen2.5-0.5B-Instruct"]["results"]}
    for setup, name in [("llama.cpp f16 cpu", "llama.cpp, official F16 GGUF"),
                        ("llama.cpp f16 selfconv cpu", "llama.cpp, self-converted F16 GGUF")]:
        if setup in by:
            r = by[setup]
            rows.append([name, with_ci(r, "mean_kl"), with_ci(r, "top1", 2), fmt(r["token_match"], 2)])
    return table(["setup (vs HF fp32, 129 prompts)", "mean KL [95% CI]", "top-1 [95% CI]",
                  "token match"], rows)


def qwen_official_vs_selfconv():
    """Qwen2.5-0.5B, each file type: official GGUF vs converted here (snapshot)."""
    snap = read("results_snapshot.json")
    model = "Qwen/Qwen2.5-0.5B-Instruct"
    sets = [("extended", snap["correctness"][model]),
            ("varied", snap["correctness_varied"].get(model))]
    rows = []
    for kind, label in [("f16", "F16"), ("q8", "Q8_0"), ("q6_k", "Q6_K"),
                        ("q5_k_m", "Q5_K_M"), ("q4_k_m", "Q4_K_M")]:
        for set_name, data in sets:
            if data is None:
                continue
            by = {r["config"]: r for r in data["results"]}
            official, mine = by.get(f"llama.cpp {kind} cpu"), by.get(f"llama.cpp {kind} selfconv cpu")
            if official is None or mine is None:
                continue
            rows.append([label, f"{set_name} ({data['prompts']})", with_ci(official, "mean_kl"),
                         with_ci(mine, "mean_kl"), with_ci(official, "top1", 2), with_ci(mine, "top1", 2)])
    return table(["file type", "prompt set (prompts)",
                  "mean KL, official GGUF (different weights)", "mean KL, self-converted",
                  "top-1, official GGUF", "top-1, self-converted"], rows)


PROVENANCE = [("Qwen2.5-0.5B", "gguf_provenance_qwen2.5-0.5b.json"),
              ("Qwen2.5-1.5B", "gguf_provenance_qwen2.5-1.5b.json"),
              ("SmolLM2-360M", "gguf_provenance_smollm2-360m.json"),
              ("Granite-4.0-350M", "gguf_provenance_granite-4.0-350m.json"),
              ("Pythia-410M", "gguf_provenance_pythia-410m.json"),
              ("GPT-2-Medium", "gguf_provenance_gpt2-medium.json")]


def provenance_row(model, f):
    """One GGUF file's tensor check against its reference, with a verdict.
    Same weights: every unquantized tensor (F32/F16/BF16) equal to the
    reference within float rounding, and every Q8_0 block equal to the
    reference quantized directly or via F16. Other quantized tensors
    (k-quants) cannot be re-created exactly here; their difference is shown."""
    exact = [r for r in f["tensors"] if "identical" in r]
    # Equal after rounding to the file's own type, or off only by float rounding.
    exact_ok = sum(r["identical"] or r["rel_l2"] <= ROUNDING for r in exact)
    q8 = [max(r["q8_blocks_identical"], r["q8_blocks_identical_via_f16"])
          for r in f["tensors"] if "q8_blocks_identical" in r]
    other = [r["rel_l2"] for r in f["tensors"] if "identical" not in r and "q8_blocks_identical" not in r]
    same = exact_ok == len(exact) and all(v == 1.0 for v in q8)
    return [model, Path(f["file"]).name, f["tensors_compared"], f"{exact_ok} of {len(exact)}",
            f"{fmt(min(q8), 3)} ({len(q8)} tensors)" if q8 else "–",
            f"{fmt(max(other))} ({len(other)} tensors)" if other else "–",
            "same weights" if same else "DIFFERENT weights"]


def gguf_provenance():
    """Every GGUF used, tensor by tensor, against the HF weights (gguf_provenance_*.json)."""
    rows = []
    for model, name in PROVENANCE:
        for f in read(name)["files"]:
            rows.append(provenance_row(model, f))
    return table(["model", "GGUF file", "tensors compared",
                  "unquantized tensors equal to reference (after rounding to the file's type)",
                  "Q8_0: smallest share of identical blocks", "other quantized: largest relative L2",
                  "verdict"], rows)


def provenance_references():
    """What each model's GGUFs were compared with."""
    rows = [[model, read(name)["reference"].split(":", 1)[0],
             Path(read(name)["reference"].split(":", 1)[1]).name] for model, name in PROVENANCE]
    return table(["model", "reference kind", "reference"], rows)


def layer_drift():
    """Mean relative L2 over the hidden layers, llama.cpp Q8_0 vs HF (layer_drift.json)."""
    d = read("layer_drift.json")
    cats = list(next(iter(d.values()))["per_category"])
    rows = [[label, f"1-{v['layers']}"] + [fmt(v["per_category"][c], 2) for c in cats]
            + [fmt(v["all"], 2), v["peak_layer"]] for label, v in d.items()]
    return table(["comparison", "layers"] + cats + ["all", "largest at layer"], rows)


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


SHORT = {"Qwen/Qwen2.5-0.5B-Instruct": "Qwen2.5-0.5B", "HuggingFaceTB/SmolLM2-360M-Instruct":
         "SmolLM2-360M", "ibm-granite/granite-4.0-350m": "Granite-4.0-350M",
         "EleutherAI/pythia-410m": "Pythia-410M", "openai-community/gpt2-medium": "GPT-2-Medium"}
SETUP_NAMES = {"hf fp32 cpu": "HF fp32", "llama.cpp q8 cpu": "llama.cpp Q8_0", "hf bf16 cpu": "HF bf16",
               "onnxruntime fp32 cpu": "ONNX Runtime fp32", "llama.cpp f16 cpu": "llama.cpp F16/BF16",
               "llama.cpp q6_k cpu": "llama.cpp Q6_K", "llama.cpp q5_k_m cpu": "llama.cpp Q5_K_M",
               "llama.cpp q4_k_m cpu": "llama.cpp Q4_K_M",
               "llama.cpp f16 selfconv cpu": "llama.cpp F16 (self-converted)",
               "llama.cpp q8 selfconv cpu": "llama.cpp Q8_0 (self-converted)",
               "llama.cpp q6_k selfconv cpu": "llama.cpp Q6_K (self-converted)",
               "llama.cpp q5_k_m selfconv cpu": "llama.cpp Q5_K_M (self-converted)",
               "llama.cpp q4_k_m selfconv cpu": "llama.cpp Q4_K_M (self-converted)", "hf fp32 cuda": "HF fp32 (GPU)",
               "hf fp16 cuda": "HF fp16 (GPU)", "hf int8 cuda": "HF int8 (GPU)",
               "hf int4 cuda": "HF int4 (GPU)"}


def with_ci(d, key, digits=3):
    """'mean [low, high]' from a result row with key and key_ci."""
    lo, hi = d[f"{key}_ci"]
    return f"{fmt(d[key], digits)} [{fmt(lo, digits)}, {fmt(hi, digits)}]"


# Qwen's official GGUF files hold different weights from the HF release
# (docs/qwen_16bit_gap.md), so every official-GGUF-vs-HF result for Qwen is
# labelled; the self-converted files ("selfconv") hold the HF weights.
DIFFERENT_WEIGHTS = "official GGUF, different weights"


def mark_model(name):
    """'Qwen2.5-0.5B (official GGUF, different weights)' for Qwen, else unchanged.
    Used where a table's Qwen entry comes from an official llama.cpp file."""
    return name.replace("Qwen2.5-0.5B", f"Qwen2.5-0.5B ({DIFFERENT_WEIGHTS})")


def analysis_name(name, q8_setup):
    """Model name in a table built on the model's own llama.cpp Q8 setup:
    'Qwen2.5-0.5B (self-converted)' when that is a file made here from the HF
    weights, labelled as different weights when it is Qwen's official file."""
    return f"{name} (self-converted)" if "selfconv" in q8_setup else mark_model(name)


def setup_name(model, setup):
    """Display name of a setup, labelled when it is an official Qwen GGUF."""
    name = SETUP_NAMES.get(setup, setup)
    if model.startswith("Qwen") and setup.startswith("llama.cpp") and "selfconv" not in setup:
        name += f" ({DIFFERENT_WEIGHTS})"
    return name


def main_results():
    """Q8_0, bf16 and ONNX vs HF fp32 on the 129 prompts, every model."""
    rows = []
    for m in read("results_summary.json"):
        for setup in [m["q8_setup"], "hf bf16 cpu", "onnxruntime fp32 cpu"]:
            if setup in m["setups"]:
                d = m["setups"][setup]
                rows.append([m["name"], setup_name(m["name"], setup), with_ci(d, "mean_kl"),
                             with_ci(d, "top1", 2), fmt(d["token_match"], 2)])
    return table(["model", "setup", "mean KL [95% CI]", "top-1 [95% CI]", "token match"], rows)


def all_setups():
    """Every CPU setup of every model on the 129 prompts (snapshot)."""
    snap = read("results_snapshot.json")["correctness"]
    kinds = ["f16", "q8", "q6_k", "q5_k_m", "q4_k_m"]
    order = ([f"llama.cpp {k} cpu" for k in kinds] + [f"llama.cpp {k} selfconv cpu" for k in kinds]
             + ["onnxruntime fp32 cpu"])
    rows = []
    for model, data in snap.items():
        by = {r["config"]: r for r in data["results"]}
        for setup in order:
            if setup in by:
                r = by[setup]
                rows.append([SHORT[model], setup_name(SHORT[model], setup), with_ci(r, "mean_kl"),
                             with_ci(r, "top1", 2), fmt(r["token_match"], 2)])
    return table(["model", "setup", "mean KL [95% CI]", "top-1 [95% CI]", "token match"], rows)


def gpu_21():
    """Qwen2.5-0.5B on the first 21 prompts, including the GPU setups."""
    d = read("results_snapshot.json")["gpu_21"]
    rows = [[setup_name("Qwen", r["config"]), with_ci(r, "mean_kl"),
             with_ci(r, "top1", 2), fmt(r["token_match"], 2)] for r in d["results"]]
    return table(["setup", "mean KL [95% CI]", "top-1 [95% CI]", "token match"], rows)


def categories_129():
    """llama.cpp Q8_0 mean KL per category, 129 prompts."""
    summary = read("results_summary.json")
    cats = list(summary[0]["setups"][summary[0]["q8_setup"]]["per_category"])
    rows = [[c] + [with_ci(m["setups"][m["q8_setup"]]["per_category"][c], "mean_kl")
                   for m in summary] for c in cats]
    return table(["category"] + [analysis_name(m["name"], m["q8_setup"]) for m in summary], rows)


def categories_varied():
    """llama.cpp Q8_0 mean KL per category, 105 varied prompts."""
    summary = read("results_summary.json")
    cats = list(summary[0]["varied"]["per_category"])
    rows = [[c] + [with_ci(m["varied"]["per_category"][c], "mean_kl") for m in summary]
            for c in cats]
    rows.append(["all"] + [with_ci(m["varied"], "mean_kl") for m in summary])
    rows.append(["top-1 (all)"] + [with_ci(m["varied"], "top1", 2) for m in summary])
    rows.append(["prompts left out"] + [", ".join(m["varied"].get("excluded_prompts", [])) or "none"
                                        for m in summary])
    return table(["category"] + [analysis_name(m["name"], m["q8_setup"]) for m in summary], rows)


def model_order():
    """Models ordered by llama.cpp Q8_0 mean KL on each prompt set (results_summary.json)."""
    summary = read("results_summary.json")
    rows = []
    for label, get in [("extended (129)", lambda m: m["setups"][m["q8_setup"]]),
                       ("varied (105)", lambda m: m["varied"])]:
        order = sorted(summary, key=lambda m: -get(m)["mean_kl"])
        rows.append([label, " > ".join(analysis_name(m["name"], m["q8_setup"]) for m in order)])
    same = rows[0][1] == rows[1][1]
    rows.append(["same order on both sets", "yes" if same else "no"])
    return table(["prompt set", "models, largest Q8_0 mean KL first"], rows)


def layer_gap():
    """Per-layer gap from HF fp32 summarised (results_summary.json, layers)."""
    rows = []
    for m in read("results_summary.json"):
        q8 = m["layers"][m["q8_setup"]]
        hidden = sorted(q8, key=int)[1:-1]  # skip embeddings (0) and the final norm
        for setup in [m["q8_setup"], "hf bf16 cpu", "onnxruntime fp32 cpu"]:
            if setup not in m["layers"]:
                continue
            v = m["layers"][setup]
            values = [v[k] for k in hidden]
            above = ("–" if setup != m["q8_setup"] or "hf bf16 cpu" not in m["layers"] else
                     f"{sum(v[k] > m['layers']['hf bf16 cpu'][k] for k in hidden)} of {len(hidden)}")
            rows.append([m["name"], setup_name(m["name"], setup), fmt(v["1"]),
                         fmt(sorted(values)[len(values) // 2]), fmt(v[max(v, key=int)]),
                         fmt(max(values) / v["1"] if v["1"] > 0 else None, 2), above])
    return table(["model", "setup", "layer 1", "median over hidden layers",
                  "after the final norm", "largest hidden layer / layer 1",
                  "hidden layers where Q8_0 is above bf16"], rows)


def pairwise_models():
    """Paired differences in Q8_0 mean KL between models (analysis.json)."""
    a = read("analysis.json")
    d = a["pairwise_models"]

    def label(pair):
        return " - ".join(analysis_name(m, a["q8_setup"][m]) for m in pair.split(" - "))
    rows = [[label(pair), fmt(v["mean_diff"]), f"[{fmt(v['ci'][0])}, {fmt(v['ci'][1])}]",
             "yes" if v["ci"][0] > 0 or v["ci"][1] < 0 else "no"] for pair, v in d.items()]
    return table(["models (first minus second)", "difference in mean KL", "95% CI",
                  "excludes 0"], rows)


def divergence():
    """Where llama.cpp Q8_0's generated text first differs (analysis.json)."""
    a = read("analysis.json")
    rows = []
    for m, setups in a["divergence"].items():
        v = setups[a["q8_setup"][m]]
        rows.append([analysis_name(m, a["q8_setup"][m]), fmt(v["share_identical_16"], 2), fmt(v["share_diverge_at_0"], 2),
                     fmt(v["median_first_div"]), fmt(v["share_match_after_div"], 2)])
    return table(["model", "share: all 16 tokens identical", "share: differs at token 0",
                  "median first differing token", "share of later tokens still matching"], rows)


def margin_auc():
    """What predicts a top-token change under Q8_0 (analysis.json)."""
    a = read("analysis.json")
    rows = [[analysis_name(m, a["q8_setup"][m]), v["n_changed"], auc_cell(v, "auc_small_ref_margin"),
             auc_cell(v, "auc_mean_layer_rel_l2"), auc_cell(v, "auc_last_layer_rel_l2"),
             fmt(v["median_margin_changed"]), fmt(v["median_margin_same"])]
            for m, v in a["layers"].items()]
    return table(["model", "prompts whose top token changed",
                  "AUC: small reference margin [95% CI]", "AUC: mean layer gap [95% CI]",
                  "AUC: last layer gap [95% CI]", "median margin (changed)",
                  "median margin (unchanged)"], rows)


def shared_prompts():
    """Prompts among the ten largest Q8_0 KLs of two or more models (analysis.json)."""
    a = read("analysis.json")["prompts"]
    rows = [[p["id"], repr(p["text"]), p["category"], p["models"]] for p in a["shared_top10"]]
    rows.append(["(expected per pair of models if the lists were random)", "", "",
                 fmt(a["expected_pair_overlap_if_random"], 2)])
    return table(["prompt", "text", "category", "models with it in their top ten"], rows)


# Below this many changed prompts, a percentile bootstrap interval of an AUC
# is likely too narrow: resampling a handful of events cannot show how much
# a new sample could differ (a stated choice, not a tested limit).
FEW_EVENTS = 10


def auc_cell(v, key):
    """'AUC [low, high]', with 'no interval' when too few prompts changed and a
    warning, with the number of changed prompts, when there are few."""
    ci, n = v.get(f"{key}_ci"), v["n_changed"]
    if not ci:
        return f"{fmt(v[key], 2)} (no interval: {n} changed prompt)"
    cell = f"{fmt(v[key], 2)} [{fmt(ci[0], 2)}, {fmt(ci[1], 2)}]"
    if n < FEW_EVENTS:
        cell += f" ({n} changed prompts: interval likely too narrow)"
    return cell


def diff_cell(v):
    """'difference [low, high]' of a paired difference, with whether it excludes 0."""
    lo, hi = v["ci"]
    return (f"{fmt(v['mean_diff'])} [{fmt(lo)}, {fmt(hi)}], "
            + ("excludes 0" if lo > 0 or hi < 0 else "includes 0"))


def qwen_findings():
    """Each Qwen finding with the official Q8_0 file and with the self-converted
    one (analysis.json, results_summary.json, sample_size.json)."""
    a, z = read("analysis.json"), read("sample_size.json")
    q = "Qwen2.5-0.5B"
    off, new = a["qwen_official"][q], {k: a[k][q] for k in ["layers", "noise"]}
    new["divergence"] = a["divergence"][q][a["q8_setup"][q]]
    summ = next(m for m in read("results_summary.json") if m["name"] == q)
    sc, of = summ["setups"][summ["q8_setup"]], summ["setups"]["llama.cpp q8 cpu"]

    def hidden_median(v):
        values = sorted(v[k] for k in sorted(v, key=int)[1:-1])
        return values[len(values) // 2]
    rows = [
        ["mean KL, extended set [95% CI]", with_ci(of, "mean_kl"), with_ci(sc, "mean_kl"),
         "results_summary"],
        ["mean KL, varied set [95% CI]", with_ci(summ["varied_official"], "mean_kl"),
         with_ci(summ["varied"], "mean_kl"), "results_summary"],
        ["Q8_0 minus HF bf16, mean KL [95% CI]", diff_cell(off["q8 - bf16"]),
         diff_cell(a["pairwise_setups"][q]["q8 - bf16"]), "analysis"],
        ["prompts whose top token changed (of 129)", off["layers"]["n_changed"],
         new["layers"]["n_changed"], "analysis"],
        ["AUC: small reference margin predicts a change", auc_cell(off["layers"], "auc_small_ref_margin"),
         auc_cell(new["layers"], "auc_small_ref_margin"), "analysis"],
        ["AUC: mean layer gap predicts a change", auc_cell(off["layers"], "auc_mean_layer_rel_l2"),
         auc_cell(new["layers"], "auc_mean_layer_rel_l2"), "analysis"],
        ["AUC: last layer gap predicts a change", auc_cell(off["layers"], "auc_last_layer_rel_l2"),
         auc_cell(new["layers"], "auc_last_layer_rel_l2"), "analysis"],
        ["share of prompts: all 16 tokens identical", fmt(off["divergence"]["share_identical_16"], 2),
         fmt(new["divergence"]["share_identical_16"], 2), "analysis"],
        ["share of prompts: Q8_0 KL above HF bf16's 99th percentile",
         fmt(off["noise"]["share_q8_above_bf16_p99"], 2),
         fmt(new["noise"]["share_q8_above_bf16_p99"], 2), "analysis"],
        [("median layer gap over hidden layers (HF bf16: "
          f"{fmt(hidden_median(summ['layers']['hf bf16 cpu']))})"),
         fmt(hidden_median(summ["layers"]["llama.cpp q8 cpu"])),
         fmt(hidden_median(summ["layers"][summ["q8_setup"]])), "results_summary"],
        ["prompts until CI width / mean <= 0.5", z["qwen_official"][q]["n_precise_mean"] or "not reached",
         z["models"][q]["n_precise_mean"] or "not reached", "sample_size"],
    ]
    return table(["finding", "official Q8_0 (different weights)",
                  "self-converted Q8_0 (HF weights)", "source (docs/figures/*.json)"], rows)


def qwen_pairs():
    """Qwen vs every other model, official and self-converted Q8_0 (analysis.json,
    sample_size.json)."""
    a, z = read("analysis.json"), read("sample_size.json")
    q = "Qwen2.5-0.5B"
    off = a["qwen_official"][q]["pairwise_models"]
    rows = []
    for pair, v in a["pairwise_models"].items():
        if not pair.startswith(q):
            continue
        other = pair.split(" - ")[1]
        key = f"{q} vs {other}"
        rows.append([other, diff_cell(off[pair]), diff_cell(v),
                     z["qwen_official_pairs"][key]["n_stable"] or "not reached",
                     z["pairs"][key]["n_stable"] or "not reached"])
    return table(["Qwen2.5-0.5B minus", "official Q8_0: difference in mean KL [95% CI]",
                  "self-converted Q8_0: difference [95% CI]",
                  "official: order stable from n prompts", "self-converted: stable from n"], rows)


def noise_floor():
    """Noise-floor summary per model (noise_stats.csv)."""
    import csv
    with open(FIGURES / "noise_stats.csv", encoding="utf-8") as f:
        rows_in = list(csv.DictReader(f))
    out = []
    for model in dict.fromkeys(r["model"] for r in rows_in):
        cells = [SHORT.get(model, model)]
        for comp in ["rerun", "onnx", "bf16"]:
            layers = [float(r["mean"]) for r in rows_in if r["model"] == model
                      and r["comparison"] == comp and r["metric"] == "rel_l2"
                      and r["layer"] not in ("0", "logits")]
            klr = [r for r in rows_in if r["model"] == model and r["comparison"] == comp
                   and r["layer"] == "logits" and r["metric"] == "kl"]
            if not layers:
                cells.append("not measured")
                continue
            k = klr[0]
            cells.append(f"layers {fmt(sum(layers) / len(layers))}; KL mean {fmt(float(k['mean']))}, "
                         f"p99 {fmt(float(k['p99']))}")
        out.append(cells)
    return table(["model", "rerun (new process)", "ONNX Runtime fp32", "HF bf16"], out)


def prompt_count():
    """Precision of the mean and stability of model order (sample_size.json)."""
    d = read("sample_size.json")
    rows = [[analysis_name(m, d["q8_setup"][m]), fmt(v["full_mean_kl"]), fmt(v["rel_ci_width"][-1], 2),
             v["n_precise_mean"] or "not reached", v["n_stable_q8_vs_bf16"] or "no bf16 data"]
            for m, v in d["models"].items()]
    return table(["model", "Q8_0 mean KL (129)", "CI width / mean at 129",
                  f"prompts until CI width / mean <= {d['stable_rel_width']}",
                  "prompts until Q8_0-vs-bf16 order is stable"], rows)


def prompt_count_widths():
    """CI width / mean of Q8_0 mean KL at every subset size (sample_size.json)."""
    d = read("sample_size.json")
    rows = [[analysis_name(m, d["q8_setup"][m]), fmt(v["full_mean_kl"], 2)]
            + [f"{w:.2f}" for w in v["rel_ci_width"]]
            + [v["n_precise_mean"] or "not reached", v["n_stable_q8_vs_bf16"] or "no bf16 data"]
            for m, v in d["models"].items()]
    return table(["model", "mean KL (129)"] + [f"n={n}" for n in d["sizes"]]
                 + ["precise from n", "Q8_0 vs bf16 order stable from n"], rows)


def prompt_count_pairs():
    """Share of subsets keeping the full-sample order of two models (sample_size.json)."""
    d = read("sample_size.json")

    def label(pair):
        return " vs ".join(analysis_name(m, d["q8_setup"][m]) for m in pair.split(" vs "))
    rows = [[label(pair), *(f"{x:.2f}" for x in v["share_same_order"]), v["n_stable"] or "not reached"]
            for pair, v in d["pairs"].items()]
    return table(["pair"] + [f"n={n}" for n in d["sizes"]] + ["stable from n"], rows)


def detectable():
    """Interval half-widths and paired differences at 129 prompts (detectable.json)."""
    d = read("detectable.json")
    rows = []
    for model, v in d.items():
        for pair, p in v["pairs"].items():
            name = SHORT[model] if "selfconv" in pair else mark_model(SHORT[model])
            rows.append([name, pair.replace("llama.cpp ", "").replace(" cpu", ""),
                         fmt(p["mean"]), f"[{fmt(p['ci'][0])}, {fmt(p['ci'][1])}]",
                         fmt(p["half_width"]), "yes" if p["excludes_zero"] else "no"])
    return table(["model", "difference", "mean KL difference", "95% CI", "half-width",
                  "detectable (CI excludes 0)"], rows)


def detectable_setups():
    """Half-width of each setup's mean KL and top-1 interval at 129 prompts."""
    d = read("detectable.json")
    rows = [[SHORT[model], setup_name(SHORT[model], s), fmt(v["mean_kl"]["half_width"]),
             fmt(v["top1"]["half_width"], 2)]
            for model, m in d.items() for s, v in m["setups"].items()]
    return table(["model", "setup", "mean KL: CI half-width", "top-1: CI half-width"], rows)


def speed():
    """Tokens per second over 5 fresh runs per setup (speed_runs5.json)."""
    d = read("speed_runs5.json")
    rows = []
    for model, v in d.items():
        for s, r in v["setups"].items():
            rows.append([SHORT[model], SETUP_NAMES.get(s, s), r["runs"], fmt(r["median"]),
                         f"{fmt(r['iqr'][0])}-{fmt(r['iqr'][1])}", f"{fmt(r['min'])}-{fmt(r['max'])}",
                         r["peak_ram_mb"]])
    return table(["model", "setup", "runs", "median tokens/s", "middle half (IQR)",
                  "slowest-fastest", "peak RAM MB"], rows)


def speed_change(earlier, name):
    """'change (was old median)' against one earlier benchmark, '–' if not measured then."""
    if name not in earlier:
        return "–"
    c = earlier[name]
    return f"{fmt(c['change'])} (was {fmt(c['median'])})"


SPEED_ORDER = ["hf fp32 cpu", "onnxruntime fp32 cpu"] + [
    f"llama.cpp {k}{tag} cpu" for tag in ["", " selfconv"]
    for k in ["f16", "q8", "q6_k", "q5_k_m", "q4_k_m"]]


def speed_clean():
    """Clean speed benchmark: randomised order, 5 fresh runs per setup (speed_clean.json)."""
    d = read("speed_clean.json")
    rows = []
    for model, v in d.items():
        for s in sorted(v["setups"], key=SPEED_ORDER.index):
            r = v["setups"][s]
            rows.append([SHORT[model], SETUP_NAMES.get(s, s), r["runs"],
                         f"{fmt(r['mean'])} ± {fmt(r['sd'], 2)}", fmt(r["median"]),
                         f"{fmt(r['iqr'][0])}-{fmt(r['iqr'][1])}", f"{fmt(r['min'])}-{fmt(r['max'])}",
                         speed_change(r["earlier"], "runs5"), speed_change(r["earlier"], "first")])
    return table(["model", "setup", "runs", "mean ± SD tokens/s", "median", "middle half (IQR)",
                  "slowest-fastest", "median change vs the earlier 5 runs",
                  "median change vs the first 3 runs"], rows)


def speed_clean_state():
    """What else the machine did during the clean benchmark (speed_clean.json)."""
    d = read("speed_clean.json")
    rows = []
    for model, v in d.items():
        st = v["state"]
        # Every process seen above 5% of a core belongs to the code editor
        # (its server and its extension), so only the count is shown.
        busy = st["busy_process_sightings"]
        rows.append([SHORT[model], st["states"], fmt(st["cpu_busy_pct_max_before"]),
                     fmt(st["cpu_busy_pct_max"]), fmt(st["loadavg_1m_max_before"]),
                     st["mem_available_mb_min"], fmt(st["waited_s_max"]),
                     ", ".join(fmt(x, 5) for x in st["cpu_mhz_values"]) or "not reported",
                     "reported" if st["temperature_reported"] else "not reported", busy])
    return table(["model", "states logged (before + after each run)",
                  "largest CPU busy % just before a run", "largest CPU busy % before or after",
                  "largest 1-min load before a run", "smallest available memory MB",
                  "longest wait for a quiet CPU s", "CPU clock MHz seen", "temperature",
                  "times an editor process was seen above 5% of a core"], rows)


def recommender(name="recommender_eval.json"):
    """Recommender picks for example limits (recommender_eval.json)."""
    d = read(name)
    limits = [f"KL <= {fmt(a)}, top-1 >= {fmt(t)}" for a, t in d["limits"]]
    rows = [[m] + [pick_cell(m, r) for r in picks] for m, picks in d["picks"].items()]
    rows.append(["agrees with raw-data pick"] + [str(d["agree"])] * len(limits))
    return table(["model"] + limits, rows)


def pick_cell(model, r):
    """One recommender pick; 'tie: A / B / ...' (fastest median first) when
    other passing setups' speed ranges overlap the pick's."""
    if not r["pick"]:
        return "none"
    if r["tied"]:
        return "tie: " + " / ".join(setup_name(model, c) for c in [r["pick"]] + r["tied"])
    return setup_name(model, r["pick"])


def engine_of(setup):
    """'HF', 'ONNX Runtime' or 'llama.cpp' for a setup label."""
    return {"hf": "HF", "onnxruntime": "ONNX Runtime"}.get(setup.split()[0], "llama.cpp")


def speed_spread():
    """Run-to-run spread of the clean speeds, per engine (speed_clean.json):
    (fastest - slowest) / median and SD / mean of each setup's five runs."""
    d = read("speed_clean.json")
    by = {}
    for v in d.values():
        for setup, r in v["setups"].items():
            by.setdefault(engine_of(setup), []).append(
                ((r["max"] - r["min"]) / r["median"], r["sd"] / r["mean"]))
    rows = []
    for engine, values in by.items():
        ranges = sorted(x for x, _ in values)
        cvs = sorted(y for _, y in values)
        rows.append([engine, len(values), fmt(ranges[len(ranges) // 2], 2), fmt(ranges[-1], 2),
                     fmt(cvs[len(cvs) // 2], 2), fmt(cvs[-1], 2)])
    return table(["engine", "setups (all models)", "range / median: median over setups",
                  "range / median: largest", "SD / mean: median", "SD / mean: largest"], rows)


def speed_sessions():
    """How far each setup's median moved between benchmark sessions, next to its
    spread within the clean session (speed_clean.json)."""
    d = read("speed_clean.json")
    names = {"runs5": "earlier 5-run session", "first": "first 3-run session"}
    rows = []
    for key, label in names.items():
        both = [(r, r["earlier"][key]) for v in d.values() for r in v["setups"].values()
                if key in r["earlier"]]
        outside = sum(not r["min"] <= e["median"] <= r["max"] for r, e in both)
        moves = sorted(abs(e["change"]) / e["median"] for _, e in both)
        rows.append([label, len(both), f"{outside} of {len(both)}",
                     fmt(moves[len(moves) // 2], 2), fmt(moves[-1], 2)])
    return table(["earlier session", "setups measured in both",
                  "earlier median outside this session's slowest-fastest range",
                  "change in median / earlier median: median", "largest"], rows)


def recommender_clean():
    """The same, from the clean speed benchmark (recommender_eval_clean.json)."""
    return recommender("recommender_eval_clean.json")


def thread_noise():
    """Thread and batch changes vs 1 thread, batch 1 (snapshot)."""
    d = read("results_snapshot.json")["thread_noise"]
    rows = []
    for model, v in d.items():
        for engine, settings in v["engines"].items():
            for name, r in settings.items():
                if name == "baseline":
                    continue
                rows.append([SHORT[model], engine, name, str(r["bit_identical"]),
                             fmt(r["max_abs_diff"]), fmt(r["mean_kl"]), r["top1_changed"]])
    return table(["model", "engine", "setting", "bit-identical", "max logit diff", "mean KL",
                  "top token changed"], rows)


def report_claims():
    """Headline claims for the report, each with the number behind it, its
    sample size, its interval, and the result file and script it comes from."""
    summary = read("results_summary.json")
    snap = read("results_snapshot.json")
    a = read("analysis.json")
    rows = []  # claim, value, sample, interval, file, script

    def add(claim, value, sample, interval, file, script):
        rows.append([claim, value, sample, interval, f"`{file}`", f"`{script}`"])

    def ci(d, key="mean_kl"):
        return f"[{fmt(d[key + '_ci'][0])}, {fmt(d[key + '_ci'][1])}]"

    def q8(m):
        return m["setups"][m["q8_setup"]]

    fig, rf = "docs/figures/", "scripts/results_figures.py"
    n = summary[0]["prompts"]
    onnx = max(summary, key=lambda m: m["setups"]["onnxruntime fp32 cpu"]["mean_kl"])
    add("ONNX Runtime fp32 matches HF fp32 to rounding on all five models (largest of the five)",
        f"{onnx['name']}: mean KL {fmt(onnx['setups']['onnxruntime fp32 cpu']['mean_kl'])}",
        f"{n} prompts per model", ci(onnx["setups"]["onnxruntime fp32 cpu"]),
        fig + "results_summary.json", rf)
    low, high = (min(summary, key=lambda m: q8(m)["mean_kl"]),
                 max(summary, key=lambda m: q8(m)["mean_kl"]))
    for m, word in [(low, "smallest"), (high, "largest")]:
        add(f"llama.cpp Q8_0's error depends on the model ({word} of the five)",
            f"{analysis_name(m['name'], m['q8_setup'])}: mean KL {fmt(q8(m)['mean_kl'])}",
            f"{n} prompts", ci(q8(m)), fig + "results_summary.json", rf)
    py = next(m for m in summary if m["name"].startswith("Pythia"))
    add("bf16 is not always closer to fp32 than Q8_0: on Pythia it is further",
        f"bf16 {fmt(py['setups']['hf bf16 cpu']['mean_kl'])} vs Q8_0 {fmt(q8(py)['mean_kl'])}",
        f"{n} prompts", f"bf16 {ci(py['setups']['hf bf16 cpu'])}, Q8_0 {ci(q8(py))}",
        fig + "results_summary.json", rf)
    qwen_files = read("gguf_weight_check.json")["Qwen/Qwen2.5-0.5B-Instruct"]
    differ = [r for r in qwen_files.values() if r.get("differ")]
    add("Every official Qwen2.5-0.5B GGUF holds different weights from the HF model",
        f"{len(differ)} of {len(qwen_files)} files differ",
        f"{differ[0]['norm_tensors']} norm tensors per file", "none (exact comparison)",
        fig + "gguf_weight_check.json", "scripts/check_gguf_weights.py")
    by = {r["config"]: r for r in snap["correctness"]["Qwen/Qwen2.5-0.5B-Instruct"]["results"]}
    for setup, claim in [("llama.cpp q8 cpu", "Qwen Q8_0, official file (different weights)"),
                         ("llama.cpp q8 selfconv cpu", "Qwen Q8_0, made here from the HF weights"),
                         ("llama.cpp f16 selfconv cpu",
                          "Qwen F16 made here from the HF weights: llama.cpp itself is close to HF")]:
        add(claim, f"mean KL {fmt(by[setup]['mean_kl'])}", f"{by[setup]['prompts']} prompts",
            ci(by[setup]), fig + "results_snapshot.json", "scripts/snapshot_results.py")
    layers = a["layers"]
    for m, key, claim in [("Qwen2.5-0.5B", "auc_small_ref_margin",
                           "The reference's own margin predicts a changed top token (Qwen)"),
                          ("GPT-2-Medium", "auc_small_ref_margin",
                           "The reference's own margin predicts a changed top token (GPT-2)"),
                          ("Qwen2.5-0.5B", "auc_mean_layer_rel_l2",
                           "The mean layer gap does not predict it (Qwen)"),
                          ("GPT-2-Medium", "auc_mean_layer_rel_l2",
                           "The mean layer gap does not predict it (GPT-2)")]:
        v = layers[m]
        lo, hi = v[key + "_ci"]
        few = " (interval likely too narrow)" if v["n_changed"] < FEW_EVENTS else ""
        add(claim, f"AUC {fmt(v[key], 2)}",
            f"{v['n_changed']} changed of {n} prompts{few}", f"[{fmt(lo, 2)}, {fmt(hi, 2)}]",
            fig + "analysis.json", "scripts/deep_analysis.py")
    for pair in ["Qwen2.5-0.5B - SmolLM2-360M", "Qwen2.5-0.5B - Granite-4.0-350M"]:
        v = a["pairwise_models"][pair]
        add(f"These two models' Q8_0 errors cannot be put in order ({pair}, self-converted Qwen)",
            f"paired difference {fmt(v['mean_diff'])}", f"{n} prompts",
            f"[{fmt(v['ci'][0])}, {fmt(v['ci'][1])}] (includes 0)",
            fig + "analysis.json", "scripts/deep_analysis.py")
    orders = [" > ".join(m["name"] for m in sorted(summary, key=lambda m: -get(m)["mean_kl"]))
              for get in (q8, lambda m: m["varied"])]
    add("The model ranking by Q8_0 mean KL is not stable across the two prompt sets",
        "same order: " + ("yes" if orders[0] == orders[1] else "no"),
        f"{n} and {summary[0]['varied']['prompts']} prompts", "none (ranking of means)",
        fig + "results_summary.json", rf)
    int4 = next(r for r in snap["gpu_21"]["results"] if r["config"] == "hf int4 cuda")
    add("HF int4 has the largest difference from fp32 of every setup (GPU, Qwen only)",
        f"mean KL {fmt(int4['mean_kl'])}", f"{snap['gpu_21']['prompts']} prompts", ci(int4),
        fig + "results_snapshot.json", "scripts/snapshot_results.py")
    speed = read("speed_clean.json")
    both = [(r, r["earlier"]["runs5"]) for v in speed.values() for r in v["setups"].values()
            if "runs5" in r["earlier"]]
    outside = sum(not r["min"] <= e["median"] <= r["max"] for r, e in both)
    runs = {r["runs"] for v in speed.values() for r in v["setups"].values()}
    add("Speeds are only comparable within one session: an earlier session's median "
        "often lies outside this session's range",
        f"{outside} of {len(both)} setups", f"{'/'.join(map(str, sorted(runs)))} runs per setup",
        "none (slowest-to-fastest range per setup)", fig + "speed_clean.json",
        "scripts/summarise_clean_speed.py")
    rec = read("recommender_eval_clean.json")
    picks = sum(len(p) for p in rec["picks"].values())
    add("Every recommender pick agrees with the answer worked out from the raw numbers",
        "agree: " + ("yes" if rec["agree"] else "no"), f"{picks} picks ({len(rec['picks'])} models x "
        f"{len(rec['limits'])} limits)", "none (exact check)",
        fig + "recommender_eval_clean.json", "scripts/recommend_eval.py")
    tok = read("token_check.json")
    danube = tok["models"]["h2oai/h2o-danube3-500m-chat"]
    smol = tok["models"]["HuggingFaceTB/SmolLM2-360M-Instruct"]
    add("Danube3 is left out: its HF and GGUF tokenizers give different token ids",
        f"{max(r['mismatches'] for r in danube.values())} of {tok['prompts']} prompts differ",
        f"{tok['prompts']} prompts", "none (exact comparison)", fig + "token_check.json",
        "scripts/check_tokens_all.py")
    add("SmolLM2's GGUF tokenizer differs from HF on one prompt, which is left out",
        f"{max(r['mismatches'] for r in smol.values())} of {tok['prompts']} prompts differ",
        f"{tok['prompts']} prompts", "none (exact comparison)", fig + "token_check.json",
        "scripts/check_tokens_all.py")
    import csv
    with open(FIGURES / "noise_stats.csv", encoding="utf-8") as f:
        rerun = [float(r["max"]) for r in csv.DictReader(f) if r["comparison"] == "rerun"
                 and r["metric"] != "cos_dist"]  # cos_dist shows float64 rounding (about 2e-16)
    add("HF fp32 rerun in a new process is bit-identical (relative L2 of every layer, and KL)",
        f"largest difference {fmt(max(rerun))}", f"{n} prompts per model",
        "none (exact comparison)", fig + "noise_stats.csv", "scripts/noise_stats.py")
    return table(["claim", "number", "sample", "95% interval", "result file", "script"], rows)


TABLES = {"prompt_sets": prompt_sets, "main_results": main_results, "all_setups": all_setups, "gpu_21": gpu_21,
          "categories_129": categories_129, "categories_varied": categories_varied,
          "pairwise_models": pairwise_models, "divergence": divergence, "margin_auc": margin_auc,
          "model_order": model_order, "layer_gap": layer_gap, "qwen_findings": qwen_findings,
          "qwen_pairs": qwen_pairs, "shared_prompts": shared_prompts, "prompt_count_widths": prompt_count_widths,
          "prompt_count_pairs": prompt_count_pairs, "speed_spread": speed_spread,
          "speed_sessions": speed_sessions,
          "noise_floor": noise_floor, "prompt_count": prompt_count, "detectable": detectable,
          "detectable_setups": detectable_setups, "speed": speed, "speed_clean": speed_clean, "speed_clean_state": speed_clean_state, "recommender": recommender, "recommender_clean": recommender_clean,
          "thread_noise": thread_noise, "report_claims": report_claims,
          "model_files": model_files, "token_check_summary": token_check_summary, "token_check_details": token_check_details,
          "q8_analysis": q8_analysis, "q8_ranks": q8_ranks, "q8_excess": q8_excess,
          "qwen_gap_tests": qwen_gap_tests, "gguf_provenance": gguf_provenance,
          "provenance_references": provenance_references, "layer_drift": layer_drift, "qwen_selfconv_files": qwen_selfconv_files,
          "qwen_selfconv_kinds": qwen_selfconv_kinds, "qwen_rescaling": qwen_rescaling,
          "qwen_selfconv_scores": qwen_selfconv_scores, "qwen_official_vs_selfconv": qwen_official_vs_selfconv, "gguf_weight_check": gguf_weight_check}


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
