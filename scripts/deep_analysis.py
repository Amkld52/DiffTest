"""Deeper analysis of the saved 129-prompt runs. Data and statistics only.

Reads results/<model>/runs-extended/ for every model in MODELS (reference
HF fp32 CPU; llama.cpp Q8, HF bf16, ONNX fp32) and writes
docs/figures/analysis.json plus a summary printed to the screen. The llama.cpp
Q8 setup is benchmark.analysis_config(model): for Qwen2.5-0.5B the Q8_0 file
made here from the HF weights. Qwen's official Q8_0 file (different weights)
is analysed as well and kept apart under "qwen_official", for comparison.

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
OTHER_SETUPS = ["hf bf16 cpu", "onnxruntime fp32 cpu"]
OFFICIAL_Q8 = "llama.cpp q8 cpu"  # Qwen's official file, kept for comparison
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


def auc_ci(score, changed, resamples=2000, seed=0):
    """Percentile bootstrap 95% interval of auc(): resample the prompts (with
    replacement), recompute the AUC; draws with no changed or no unchanged
    prompt are skipped. None if fewer than two prompts changed."""
    score, changed = np.asarray(score, dtype=np.float64), np.asarray(changed, dtype=bool)
    if changed.sum() < 2:
        return None
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(resamples):
        pick = rng.integers(0, len(score), len(score))
        c = changed[pick]
        if c.any() and not c.all():
            values.append(auc(list(score[pick][c]), list(score[pick][~c])))
    return [float(v) for v in np.quantile(values, [0.025, 0.975])]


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


def setups_for(model_id):
    """The model's Q8 setup first, then the other setups; for a model whose
    analysis uses a self-converted file, the official Q8 file is added last."""
    q8 = b.analysis_config(model_id)
    return [q8] + OTHER_SETUPS + ([OFFICIAL_Q8] if q8 != OFFICIAL_Q8 else [])


def per_prompt(model_id):
    """Per-prompt numbers for every setup against the reference."""
    b.use_model(model_id, "")
    ref = load_run(run_dir(REFERENCE, "extended"))
    out = {"prompts": [{"id": r.prompt_id, "category": r.category, "text": r.prompt}
                       for r in ref.records]}
    p_ref = [softmax(r.logits) for r in ref.records]
    out["margin"] = [float(np.sort(p)[-1] - np.sort(p)[-2]) for p in p_ref]
    for setup in setups_for(model_id):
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
    out["q8_setup"] = b.analysis_config(model_id)
    return out


def paired_diff(a, c):
    d = np.asarray(a) - np.asarray(c)
    lo, hi = bootstrap_ci(d)
    return {"mean_diff": float(d.mean()), "ci": [lo, hi],
            "ratio_of_means": float(np.mean(a) / np.mean(c)) if np.mean(c) > 0 else None}


def divergence_stats(rows):
    """(b) Where the generated tokens first differ from the reference."""
    fds = [r["first_div"] for r in rows]
    diverged = [f for f in fds if f is not None]
    # tokens left after the first difference, within the 16 generated
    left = [min(r["n_ref_tokens"], N_NEW) - r["first_div"] - 1 for r in rows
            if r["first_div"] is not None]
    after = [r["match_after_div"] for r in rows if r["first_div"] is not None]
    return {"share_identical_16": fds.count(None) / len(fds),
            "share_diverge_at_0": sum(f == 0 for f in diverged) / len(fds),
            "median_first_div": float(np.median(diverged)) if diverged else None,
            "mean_first_div": float(np.mean(diverged)) if diverged else None,
            "share_match_after_div": (float(np.mean([a / n for a, n in zip(after, left) if n > 0]))
                                      if diverged else None),
            "histogram": [sum(f == i for f in diverged) for i in range(N_NEW)]
            + [fds.count(None)]}


def layer_stats(q8, margin):
    """(c) Do layer gaps or the reference margin predict a top-token change?"""
    changed = [i for i, r in enumerate(q8) if r["top1_changed"]]
    same = [i for i, r in enumerate(q8) if not r["top1_changed"]]
    flags = [bool(r["top1_changed"]) for r in q8]
    return {
        "n_changed": len(changed),
        "mean_layer_rel_l2_changed": float(np.mean([q8[i]["mean_layer_rel_l2"] for i in changed])) if changed else None,
        "mean_layer_rel_l2_same": float(np.mean([q8[i]["mean_layer_rel_l2"] for i in same])),
        "auc_mean_layer_rel_l2": auc([q8[i]["mean_layer_rel_l2"] for i in changed],
                                     [q8[i]["mean_layer_rel_l2"] for i in same]),
        "auc_last_layer_rel_l2": auc([q8[i]["last_layer_rel_l2"] for i in changed],
                                     [q8[i]["last_layer_rel_l2"] for i in same]),
        # small margin -> change, so score = -margin
        "auc_small_ref_margin": auc([-margin[i] for i in changed], [-margin[i] for i in same]),
        # 95% intervals of the three AUCs (prompts resampled)
        "auc_mean_layer_rel_l2_ci": auc_ci([r["mean_layer_rel_l2"] for r in q8], flags),
        "auc_last_layer_rel_l2_ci": auc_ci([r["last_layer_rel_l2"] for r in q8], flags),
        "auc_small_ref_margin_ci": auc_ci([-m for m in margin], flags),
        "median_margin_changed": float(np.median([margin[i] for i in changed])) if changed else None,
        "median_margin_same": float(np.median([margin[i] for i in same])),
        "spearman_kl_vs_mean_layer": spearman([r["kl"] for r in q8],
                                              [r["mean_layer_rel_l2"] for r in q8])}


def noise_stats(q8, model_data):
    """(e) Share of prompts whose Q8 KL is above the ONNX / bf16 percentiles."""
    onnx_kl = [r["kl"] for r in model_data["onnxruntime fp32 cpu"]]
    q8_kl = np.asarray([r["kl"] for r in q8])
    onnx_p99 = float(np.percentile(onnx_kl, 99))
    noise = {"onnx_kl_p99": onnx_p99,
             "share_q8_above_onnx_p99": float((q8_kl > onnx_p99).mean())}
    if "hf bf16 cpu" in model_data:
        bf16_kl = [r["kl"] for r in model_data["hf bf16 cpu"]]
        bf16_p95, bf16_p99 = (float(v) for v in np.percentile(bf16_kl, [95, 99]))
        noise.update({"bf16_kl_p95": bf16_p95, "bf16_kl_p99": bf16_p99,
                      "share_q8_above_bf16_p95": float((q8_kl > bf16_p95).mean()),
                      "share_q8_above_bf16_p99": float((q8_kl > bf16_p99).mean()),
                      "share_bf16_above_onnx_p99":
                          float((np.asarray(bf16_kl) > onnx_p99).mean())})
    return noise


def fig_margin(data, names):
    """Each prompt's reference margin (top-1 minus top-2 probability, log x),
    one row per model; prompts whose top token changed under Q8 are orange
    and larger, the rest blue. Qwen's row uses its self-converted Q8_0."""
    from html import escape

    from results_figures import LogAxis, legend, paint, q8_note, svg_open, x_grid
    width, left, right, top, row = 760, 140, 30, 72, 50
    height = top + row * len(names) + 44
    axis = LogAxis(-4, 0, left, width - right)
    out = svg_open(width, height, "Where llama.cpp Q8 changes the top token",
                   "Reference top-1 minus top-2 probability for every prompt, five "
                   "models; prompts whose top token changed under Q8 highlighted")
    legend(out, [("top token unchanged", "s1"), ("top token changed by Q8", "s2")], 16, 50)
    q8_note(out, width, 50)
    x_grid(out, axis, top - 6, top + row * len(names) - 6)
    out.append(f'<text x="{(left + width - right) / 2}" y="{height - 8}" text-anchor="middle" '
               f'{paint("f", "ink2")}>reference margin: probability of the top token minus '
               "the second, log scale (small = nearly a tie)</text>")
    for i, m in enumerate(names):
        y0 = top + row * i + row / 2 - 6
        out.append(f'<text x="{left - 12}" y="{y0 + 4:.1f}" text-anchor="end" '
                   f'font-weight="600" {paint("f", "ink")}>{escape(m)}</text>')
        rows = data[m][data[m]["q8_setup"]]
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
    names = [s for _, s in MODELS]
    q8_of = {m: data[m]["q8_setup"] for m in names}
    result = {"models": names, "q8_setup": q8_of, "pairwise_models": {},
              "pairwise_setups": {}, "divergence": {}, "layers": {}, "prompts": {},
              "noise": {}}

    # (a) pairwise: models (Q8 KL), then setups within each model
    for i, m1 in enumerate(names):
        for m2 in names[i + 1:]:
            k1 = [r["kl"] for r in data[m1][q8_of[m1]]]
            k2 = [r["kl"] for r in data[m2][q8_of[m2]]]
            result["pairwise_models"][f"{m1} - {m2}"] = paired_diff(k1, k2)
    for m in names:
        if "hf bf16 cpu" not in data[m]:
            continue
        kq = [r["kl"] for r in data[m][q8_of[m]]]
        kb = [r["kl"] for r in data[m]["hf bf16 cpu"]]
        result["pairwise_setups"][m] = {"q8 - bf16": paired_diff(kq, kb)}

    # (b) first divergence, (c) layers vs top-1 change, (e) noise
    for m in names:
        result["divergence"][m] = {setup: divergence_stats(data[m][setup])
                                   for setup in [q8_of[m]] + OTHER_SETUPS if setup in data[m]}
        result["layers"][m] = layer_stats(data[m][q8_of[m]], data[m]["margin"])
        result["noise"][m] = noise_stats(data[m][q8_of[m]], data[m])
    # The same three for Qwen's official Q8_0 file (different weights), so the
    # docs can show what changed when the self-converted file replaced it.
    result["qwen_official"] = {}
    for m in names:
        if q8_of[m] != OFFICIAL_Q8 and OFFICIAL_Q8 in data[m]:
            rows = data[m][OFFICIAL_Q8]
            result["qwen_official"][m] = {"setup": OFFICIAL_Q8,
                                          "divergence": divergence_stats(rows),
                                          "layers": layer_stats(rows, data[m]["margin"]),
                                          "noise": noise_stats(rows, data[m]),
                                          "mean_kl": float(np.mean([r["kl"] for r in rows]))}
            k_off = [r["kl"] for r in rows]
            result["qwen_official"][m]["pairwise_models"] = {
                f"{m} - {m2}": paired_diff(k_off, [r["kl"] for r in data[m2][q8_of[m2]]])
                for m2 in names if m2 != m}
            if "hf bf16 cpu" in data[m]:
                result["qwen_official"][m]["q8 - bf16"] = paired_diff(
                    k_off, [r["kl"] for r in data[m]["hf bf16 cpu"]])

    # (d) most divergent prompts
    worst = {}
    for m in names:
        q8 = data[m][q8_of[m]]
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
        d = result["divergence"][m][q8_of[m]]
        print(m, "Q8 first divergence:", {k: v for k, v in d.items() if k != "histogram"})
    print("shared top-10:", result["prompts"]["shared_top10"])
    print(f"saved {out}/analysis.json and margin-vs-change.svg")


if __name__ == "__main__":
    main()
