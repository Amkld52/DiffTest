"""Deeper analysis of the saved 129-prompt runs. Data and statistics only.

Reads results/<model>/runs-extended/ for every model in MODELS (reference
HF fp32 CPU; llama.cpp Q8, HF bf16, ONNX fp32) and writes
docs/figures/analysis.json plus a summary printed to the screen:

 (a) pairwise   differences in mean KL between models (same setup) and between
                setups (same model), with paired bootstrap 95% CIs. Paired:
                the prompts are the same, so each prompt's difference is
                resampled, which removes prompt-to-prompt variation shared by
                both sides.
 (b) divergence where the generated tokens first differ from the reference
                (position 0-15, or "none" within 16), and how many tokens still
                match after that point.
 (c) layers     whether prompts whose top token changes have larger layer
                deviations, and whether the reference's own margin (top-1 minus
                top-2 logit probability) predicts a change. Reported as the AUC:
                the chance that a randomly chosen changed prompt scores higher
                (or, for the margin, lower) than a randomly chosen unchanged one.
                0.5 = no signal, 1.0 = perfect separation.
 (d) prompts    the most divergent prompts per model, how often the same prompt
                is among the worst on several models, and the rank correlation
                (Spearman) between prompt length in tokens and KL.
 (e) noise      the share of prompts whose Q8 KL is above the ONNX (engine)
                99th percentile and above the bf16 95th/99th percentile.

Also draws docs/figures/margin-vs-change.svg (part c).

Usage: python scripts/deep_analysis.py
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
REFERENCE = "hf fp32 cpu"
SETUPS = ["llama.cpp q8 cpu", "hf bf16 cpu", "onnxruntime fp32 cpu"]
N_NEW = 16
OUT = Path("docs/figures")  # analysis.json and margin-vs-change.svg go here


def softmax(x):
    x = x.astype(np.float64) - x.max()
    e = np.exp(x)
    return e / e.sum()


def first_divergence(ref_ids, ids):
    """Index of the first differing generated token; None if the shorter one
    is a prefix of the other and both stop at the same place."""
    for i, (a, c) in enumerate(zip(ref_ids, ids)):
        if a != c:
            return i
    return None if len(ref_ids) == len(ids) else min(len(ref_ids), len(ids))


def auc(pos, neg):
    """P(random pos > random neg), ties count half (Mann-Whitney U / n1 n2)."""
    if not pos or not neg:
        return None
    pos, neg = np.asarray(pos), np.asarray(neg)
    greater = (pos[:, None] > neg[None, :]).sum()
    ties = (pos[:, None] == neg[None, :]).sum()
    return float((greater + 0.5 * ties) / (len(pos) * len(neg)))


def spearman(x, y):
    """Rank correlation (average ranks for ties)."""
    def ranks(v):
        v = np.asarray(v, dtype=np.float64)
        order = v.argsort()
        r = np.empty(len(v))
        r[order] = np.arange(len(v))
        for value in np.unique(v):  # average the ranks of tied values
            tied = v == value
            r[tied] = r[tied].mean()
        return r
    rx, ry = ranks(x), ranks(y)
    return float(np.corrcoef(rx, ry)[0, 1])


def per_prompt(model_id):
    """Per-prompt numbers for every setup against the reference."""
    b.use_model(model_id, "")
    ref = load_run(run_dir(REFERENCE, "extended"))
    out = {"prompts": [{"id": r.prompt_id, "category": r.category, "text": r.prompt}
                       for r in ref.records]}
    p_ref = [softmax(r.logits) for r in ref.records]
    out["margin"] = [float(np.sort(p)[-1] - np.sort(p)[-2]) for p in p_ref]
    for setup in SETUPS:
        if not (run_dir(setup, "extended") / "run.json").exists():
            continue  # e.g. no bf16 run for GPT-2 (too slow on this CPU)
        run = load_run(run_dir(setup, "extended"))
        rows = []
        for r, o in zip(ref.records, run.records):
            acts_r, acts_o = r.activations, o.activations
            layers = sorted(acts_r)[1:]  # skip index 0 (embeddings)
            rel = [float(np.linalg.norm(acts_o[k].astype(np.float64) - acts_r[k])
                         / np.linalg.norm(acts_r[k].astype(np.float64))) for k in layers]
            fd = first_divergence(r.token_ids, o.token_ids)
            after = (None if fd is None else
                     sum(a == c for a, c in zip(r.token_ids[fd + 1:], o.token_ids[fd + 1:])))
            rows.append({"kl": kl(r.logits, o.logits),
                         "top1_changed": int(np.argmax(r.logits) != np.argmax(o.logits)),
                         "first_div": fd, "match_after_div": after,
                         "mean_layer_rel_l2": float(np.mean(rel)),
                         "last_layer_rel_l2": rel[-1], "n_ref_tokens": len(r.token_ids)})
        out[setup] = rows
    return out


def paired_diff(a, c):
    d = np.asarray(a) - np.asarray(c)
    lo, hi = bootstrap_ci(d)
    return {"mean_diff": float(d.mean()), "ci": [lo, hi],
            "ratio_of_means": float(np.mean(a) / np.mean(c)) if np.mean(c) > 0 else None}


def fig_margin(data, names):
    """Each prompt's reference margin (top-1 minus top-2 probability, log x),
    one row per model; prompts whose top token changed under Q8 are orange
    and larger, the rest blue."""
    from html import escape

    from results_figures import LogAxis, legend, paint, svg_open, x_grid
    width, left, right, top, row = 760, 140, 30, 72, 50
    height = top + row * len(names) + 44
    axis = LogAxis(-4, 0, left, width - right)
    out = svg_open(width, height, "Where llama.cpp Q8 changes the top token",
                   "Reference top-1 minus top-2 probability for every prompt, five "
                   "models; prompts whose top token changed under Q8 highlighted")
    legend(out, [("top token unchanged", "s1"), ("top token changed by Q8", "s2")], 16, 50)
    x_grid(out, axis, top - 6, top + row * len(names) - 6)
    out.append(f'<text x="{(left + width - right) / 2}" y="{height - 8}" text-anchor="middle" '
               f'{paint("f", "ink2")}>reference margin: probability of the top token minus '
               "the second, log scale (small = nearly a tie)</text>")
    for i, m in enumerate(names):
        y0 = top + row * i + row / 2 - 6
        out.append(f'<text x="{left - 12}" y="{y0 + 4:.1f}" text-anchor="end" '
                   f'font-weight="600" {paint("f", "ink")}>{escape(m)}</text>')
        rows = data[m]["llama.cpp q8 cpu"]
        # unchanged first, so the changed (rarer) dots are drawn on top
        for changed in (0, 1):
            for j, r in enumerate(rows):
                if r["top1_changed"] != changed:
                    continue
                x = axis(max(data[m]["margin"][j], 1e-4))
                y = y0 + ((j * 7) % 15 - 7)  # fixed jitter so dots do not stack
                slot, rad = ("s2", 4) if changed else ("s1", 2.5)
                tip = (f"{m}, {data[m]['prompts'][j]['id']}: margin "
                       f"{data[m]['margin'][j]:.4f}, KL {r['kl']:.4f}")
                out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{rad}" {paint("f", slot)} '
                           f'opacity="{0.95 if changed else 0.55}"><title>{escape(tip)}'
                           "</title></circle>")
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main(out=OUT):
    """Write analysis.json and the margin figure into `out`."""
    data = {short: per_prompt(model_id) for model_id, short in MODELS}
    tokenizer_lengths = {}
    from transformers import AutoTokenizer  # prompt length in each model's tokens
    for model_id, short in MODELS:
        tok = AutoTokenizer.from_pretrained(model_id)
        tokenizer_lengths[short] = [len(tok(p["text"])["input_ids"])
                                    for p in data[short]["prompts"]]
    result = {"models": [s for _, s in MODELS], "pairwise_models": {}, "pairwise_setups": {},
              "divergence": {}, "layers": {}, "prompts": {}, "noise": {}}

    # (a) pairwise: models (Q8 KL), then setups within each model
    names = [s for _, s in MODELS]
    for i, m1 in enumerate(names):
        for m2 in names[i + 1:]:
            k1 = [r["kl"] for r in data[m1]["llama.cpp q8 cpu"]]
            k2 = [r["kl"] for r in data[m2]["llama.cpp q8 cpu"]]
            result["pairwise_models"][f"{m1} - {m2}"] = paired_diff(k1, k2)
    for m in names:
        if "hf bf16 cpu" not in data[m]:
            continue
        kq = [r["kl"] for r in data[m]["llama.cpp q8 cpu"]]
        kb = [r["kl"] for r in data[m]["hf bf16 cpu"]]
        result["pairwise_setups"][m] = {"q8 - bf16": paired_diff(kq, kb)}

    # (b) first divergence, (c) layers vs top-1 change, (e) noise
    for m in names:
        result["divergence"][m] = {}
        for setup in SETUPS:
            if setup not in data[m]:
                continue
            rows = data[m][setup]
            fds = [r["first_div"] for r in rows]
            diverged = [f for f in fds if f is not None]
            result["divergence"][m][setup] = {
                "share_identical_16": fds.count(None) / len(fds),
                "share_diverge_at_0": sum(f == 0 for f in diverged) / len(fds),
                "median_first_div": float(np.median(diverged)) if diverged else None,
                "mean_first_div": float(np.mean(diverged)) if diverged else None,
                "share_match_after_div": (float(np.mean(
                    [r["match_after_div"] / max(1, min(r["n_ref_tokens"], N_NEW) - r["first_div"] - 1)
                     for r in rows if r["first_div"] is not None
                     and min(r["n_ref_tokens"], N_NEW) - r["first_div"] - 1 > 0]))
                    if diverged else None),
                "histogram": [sum(f == i for f in diverged) for i in range(N_NEW)]
                + [fds.count(None)]}
        q8 = data[m]["llama.cpp q8 cpu"]
        changed = [i for i, r in enumerate(q8) if r["top1_changed"]]
        same = [i for i, r in enumerate(q8) if not r["top1_changed"]]
        margin = data[m]["margin"]
        result["layers"][m] = {
            "n_changed": len(changed),
            "mean_layer_rel_l2_changed": float(np.mean([q8[i]["mean_layer_rel_l2"] for i in changed])) if changed else None,
            "mean_layer_rel_l2_same": float(np.mean([q8[i]["mean_layer_rel_l2"] for i in same])),
            "auc_mean_layer_rel_l2": auc([q8[i]["mean_layer_rel_l2"] for i in changed],
                                         [q8[i]["mean_layer_rel_l2"] for i in same]),
            "auc_last_layer_rel_l2": auc([q8[i]["last_layer_rel_l2"] for i in changed],
                                         [q8[i]["last_layer_rel_l2"] for i in same]),
            # small margin -> change, so score = -margin
            "auc_small_ref_margin": auc([-margin[i] for i in changed], [-margin[i] for i in same]),
            "median_margin_changed": float(np.median([margin[i] for i in changed])) if changed else None,
            "median_margin_same": float(np.median([margin[i] for i in same])),
            "spearman_kl_vs_mean_layer": spearman([r["kl"] for r in q8],
                                                  [r["mean_layer_rel_l2"] for r in q8])}
        onnx_kl = [r["kl"] for r in data[m]["onnxruntime fp32 cpu"]]
        q8_kl = np.asarray([r["kl"] for r in q8])
        onnx_p99 = float(np.percentile(onnx_kl, 99))
        noise = {"onnx_kl_p99": onnx_p99,
                 "share_q8_above_onnx_p99": float((q8_kl > onnx_p99).mean())}
        if "hf bf16 cpu" in data[m]:
            bf16_kl = [r["kl"] for r in data[m]["hf bf16 cpu"]]
            bf16_p95, bf16_p99 = (float(v) for v in np.percentile(bf16_kl, [95, 99]))
            noise.update({"bf16_kl_p95": bf16_p95, "bf16_kl_p99": bf16_p99,
                          "share_q8_above_bf16_p95": float((q8_kl > bf16_p95).mean()),
                          "share_q8_above_bf16_p99": float((q8_kl > bf16_p99).mean()),
                          "share_bf16_above_onnx_p99":
                              float((np.asarray(bf16_kl) > onnx_p99).mean())})
        result["noise"][m] = noise

    # (d) most divergent prompts
    worst = {}
    for m in names:
        q8 = data[m]["llama.cpp q8 cpu"]
        order = sorted(range(len(q8)), key=lambda i: q8[i]["kl"], reverse=True)
        worst[m] = order[:10]
        result["prompts"][m] = {
            "top10": [{"id": data[m]["prompts"][i]["id"],
                       "category": data[m]["prompts"][i]["category"],
                       "text": data[m]["prompts"][i]["text"], "kl": q8[i]["kl"],
                       "top1_changed": q8[i]["top1_changed"],
                       "ref_margin": data[m]["margin"][i]} for i in order[:10]],
            "spearman_kl_vs_length": spearman([r["kl"] for r in q8], tokenizer_lengths[m]),
            "spearman_kl_vs_ref_margin": spearman([r["kl"] for r in q8], data[m]["margin"])}
    counts = {}
    for m in names:
        for i in worst[m]:
            counts[i] = counts.get(i, 0) + 1
    shared = sorted(((c, i) for i, c in counts.items() if c >= 2), reverse=True)
    prompts0 = data[names[0]]["prompts"]
    result["prompts"]["shared_top10"] = [{"id": prompts0[i]["id"], "text": prompts0[i]["text"],
                                          "category": prompts0[i]["category"],
                                          "models": c} for c, i in shared]
    # Expected overlap if the top-10 lists were random: 10 * 10 / 129 per pair.
    result["prompts"]["expected_pair_overlap_if_random"] = 10 * 10 / len(prompts0)

    out.mkdir(parents=True, exist_ok=True)
    (out / "analysis.json").write_text(json.dumps(result, indent=1, ensure_ascii=False),
                                       encoding="utf-8")
    (out / "margin-vs-change.svg").write_text(fig_margin(data, names), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ["pairwise_models", "pairwise_setups", "layers",
                                             "noise"]}, indent=1)[:6000])
    for m in names:
        d = result["divergence"][m]["llama.cpp q8 cpu"]
        print(m, "Q8 first divergence:", {k: v for k, v in d.items() if k != "histogram"})
    print("shared top-10:", result["prompts"]["shared_top10"])
    print(f"saved {out}/analysis.json and margin-vs-change.svg")


if __name__ == "__main__":
    main()
