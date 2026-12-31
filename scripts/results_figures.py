"""Figures and a summary file for docs/results.md, from the saved results.

For each model in MODELS it reads (all written by the other scripts):
  results/<model>/runs-extended/<setup>/          saved 129-prompt runs
      (hf-fp32-cpu = reference, llama.cpp-q8-cpu, onnxruntime-fp32-cpu,
       hf-bf16-cpu from noise_stats.py)
  results/<model>/correctness-extended.json        Q8 and ONNX vs reference
  results/<model>/benchmark.json                   speed (benchmark.py --runs 3)
  results/<model>/noise_stats.csv                  noise per layer
and writes
  docs/figures/results_summary.json   every number docs/results.md uses, each
                                      with the file it came from
  docs/figures/kl-by-setup.svg        mean KL per model and setup, 95% CI
  docs/figures/q8-kl-by-category.svg  llama.cpp Q8 mean KL per category
  docs/figures/q8-kl-varied-by-category.svg  the same for the varied prompts
  docs/figures/layer-gap.svg          per-layer relative L2 for each setup

The llama.cpp Q8 setup of each model is benchmark.analysis_config(model):
for Qwen2.5-0.5B the Q8_0 file made here from the HF weights (its official
GGUF holds different weights). The summary records it as "q8_setup"; Qwen's
official Q8_0 is kept in the summary too, but not drawn.

Usage: python scripts/results_figures.py
"""
import csv
import json
import math
from html import escape
from pathlib import Path

import benchmark as b
import numpy as np
from collect_runs import run_dir
from correctness import compare
from pareto import DARK, LIGHT

from difftest.collect import Run, load_run

MODELS = [("Qwen/Qwen2.5-0.5B-Instruct", "Qwen2.5-0.5B"),
          ("HuggingFaceTB/SmolLM2-360M-Instruct", "SmolLM2-360M"),
          ("ibm-granite/granite-4.0-350m", "Granite-4.0-350M"),
          ("EleutherAI/pythia-410m", "Pythia-410M"),
          ("openai-community/gpt2-medium", "GPT-2-Medium")]
# setup label -> (short name, colour slot). Slots 1-3 of the reference
# palette, which stay distinguishable for colour-blind readers in any pairing.
# "llama.cpp q8 cpu" stands for each model's Q8 setup (see q8_label).
SETUPS = {"llama.cpp q8 cpu": ("llama.cpp Q8", "s1"),
          "hf bf16 cpu": ("HF bf16", "s2"),
          "onnxruntime fp32 cpu": ("ONNX Runtime fp32", "s3")}
REFERENCE = "hf fp32 cpu"
OUT = Path("docs/figures")
# Prompts whose token ids differ between the HF tokenizer and the model's
# GGUF, found by scripts/check_gguf_tokens.py. They are left out of the
# HF-vs-llama.cpp comparison. SmolLM2's GGUF merges "\n\n" into one token
# where HF uses two, in this one varied prompt ("Give two reasons why ...").
TOKEN_MISMATCHES = {"HuggingFaceTB/SmolLM2-360M-Instruct": {"varied": ["p041"]}}


# ---------------------------------------------------------------- data

OFFICIAL_Q8 = "llama.cpp q8 cpu"


def q8_label(data, label):
    """The setup a figure draws for SETUPS entry `label`: the model's own Q8
    setup for "llama.cpp q8 cpu", else `label` itself."""
    return data["q8_setup"] if label == OFFICIAL_Q8 else label


def varied_compare(model_id, setup):
    """`setup` vs HF fp32 on the varied prompt set, or None if not collected."""
    if not all((run_dir(label, "varied") / "run.json").exists() for label in [REFERENCE, setup]):
        return None
    ref_v = load_run(run_dir(REFERENCE, "varied"))
    q8_v = load_run(run_dir(setup, "varied"))
    # Leave out prompts the two engines tokenize differently (their inputs
    # were not the same, so the comparison would not be fair).
    skip = TOKEN_MISMATCHES.get(model_id, {}).get("varied", [])
    keep = {i for i, r in enumerate(ref_v.records) if r.prompt_id not in skip}
    varied = compare(Run(ref_v.info, [r for i, r in enumerate(ref_v.records) if i in keep]),
                     Run(q8_v.info, [r for i, r in enumerate(q8_v.records) if i in keep]))
    varied["source"] = str(run_dir(setup, "varied"))
    varied["excluded_prompts"] = skip
    return varied


def model_data(model_id):
    """Everything the write-up needs for one model, with source files."""
    b.use_model(model_id, "")
    folder = b.results_dir()
    ref = load_run(run_dir(REFERENCE, "extended"))
    data = {"model": model_id, "model_version": ref.info["model_version"],
            "prompts": len(ref.records), "setups": {}, "layers": {},
            "q8_setup": b.analysis_config(model_id)}
    labels = [q8_label(data, label) for label in SETUPS]
    if data["q8_setup"] != OFFICIAL_Q8:
        labels.append(OFFICIAL_Q8)  # Qwen's official file, kept for comparison
    for label in labels:
        if not (run_dir(label, "extended") / "run.json").exists():
            continue  # e.g. no bf16 run for GPT-2 (too slow on this CPU)
        run = load_run(run_dir(label, "extended"))
        result = compare(ref, run)  # same function as correctness.py
        result["source"] = str(run_dir(label, "extended"))
        data["setups"][label] = result
        data["layers"][label] = layer_means(ref, run)
    bench = json.loads((folder / "benchmark.json").read_text(encoding="utf-8"))
    data["speed"] = {r["config"]: {k: r[k] for k in
                                   ["tokens_per_s", "tokens_per_s_min", "tokens_per_s_max"]}
                     for r in bench["results"]}
    data["speed_source"] = str(folder / "benchmark.json")
    data["speed_runs"] = bench["runs"]
    # Cross-check: correctness-extended.json must agree with the runs.
    saved = json.loads((folder / "correctness-extended.json").read_text(encoding="utf-8"))
    for r in saved["results"]:
        if r["config"] in data["setups"]:
            assert math.isclose(r["mean_kl"], data["setups"][r["config"]]["mean_kl"],
                                rel_tol=1e-9, abs_tol=1e-15), r["config"]
    data["noise_source"] = str(folder / "noise_stats.csv")
    with open(folder / "noise_stats.csv", encoding="utf-8") as f:
        data["noise"] = [row for row in csv.DictReader(f) if row["layer"] == "logits"]
    # The varied prompt set (105 prompts, five new categories), when collected.
    varied = varied_compare(model_id, data["q8_setup"])
    if varied is not None:
        data["varied"] = varied
    if data["q8_setup"] != OFFICIAL_Q8:
        data["varied_official"] = varied_compare(model_id, OFFICIAL_Q8)
    return data


def layer_means(ref, run):
    """Mean relative L2 over prompts for each layer key (last prompt token)."""
    sums = {}
    for r, o in zip(ref.records, run.records):
        acts_r, acts_o = r.activations, o.activations
        for layer, y in acts_r.items():
            x = acts_o[layer].astype(np.float64)
            y = y.astype(np.float64)
            sums.setdefault(layer, []).append(float(np.linalg.norm(x - y) / np.linalg.norm(y)))
    return {layer: float(np.mean(v)) for layer, v in sorted(sums.items())}


# ---------------------------------------------------------------- drawing

def paint(kind, role):
    """Light colour written on the element (works in any viewer) plus a
    class that the dark-mode rule overrides."""
    attr = "fill" if kind == "f" else "stroke"
    return f'{attr}="{LIGHT[role]}" class="{kind}-{role}"'


def svg_open(width, height, title, label):
    dark = "".join(f".f-{r}{{fill:{c}}}.k-{r}{{stroke:{c}}}" for r, c in DARK.items())
    return [(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
             f'width="{width}" height="{height}" role="img" aria-label="{escape(label)}">'),
            ("<style>text{font-family:system-ui,-apple-system,'Segoe UI',sans-serif;"
             "font-size:12px}" f"@media (prefers-color-scheme: dark){{{dark}}}</style>"),
            f'<rect width="{width}" height="{height}" {paint("f", "surface")}/>',
            (f'<text x="16" y="24" font-size="15" font-weight="600" {paint("f", "ink")}>'
             f"{escape(title)}</text>")]


class LogAxis:
    """Maps values to pixels on a log10 scale between two powers of ten."""

    def __init__(self, lo_exp, hi_exp, start, end):
        self.lo, self.hi, self.start, self.end = lo_exp, hi_exp, start, end

    def __call__(self, v):
        e = math.log10(max(v, 10.0 ** self.lo))
        return self.start + (self.end - self.start) * (e - self.lo) / (self.hi - self.lo)

    def ticks(self, step=1):
        return range(self.lo, self.hi + 1, step)


def x_grid(out, axis, top, bottom, step=1):
    """Vertical hairlines and 1e-N labels for a horizontal log axis."""
    for e in axis.ticks(step):
        x = axis(10.0 ** e)
        out.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{top}" y2="{bottom}" '
                   f'{paint("k", "grid")} stroke-width="1"/>')
        out.append(f'<text x="{x:.1f}" y="{bottom + 16}" text-anchor="middle" '
                   f'{paint("f", "ink2")}>1e{e}</text>')


def dot_with_ci(out, x, lo, hi, y, slot, tip, r=5):
    """95% CI as a thin line, the mean as a ringed dot, a native tooltip."""
    out.append(f"<g><title>{escape(tip)}</title>")
    out.append(f'<line x1="{lo:.1f}" x2="{hi:.1f}" y1="{y:.1f}" y2="{y:.1f}" '
               f'{paint("k", slot)} stroke-width="2" stroke-linecap="round"/>')
    out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" {paint("f", slot)} '
               f'stroke="{LIGHT["surface"]}" stroke-width="2"/>')
    # invisible, larger hit target for the tooltip
    out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="12" fill="transparent"/></g>')


def legend(out, items, x, y):
    """[(name, slot)] as dot + text, left to right."""
    for name, slot in items:
        out.append(f'<circle cx="{x + 5}" cy="{y - 4}" r="5" {paint("f", slot)}/>')
        out.append(f'<text x="{x + 15}" y="{y}" {paint("f", "ink2")}>{escape(name)}</text>')
        x += 30 + 7 * len(name)


def q8_note(out, width, y):
    """Right-aligned note: which Qwen Q8_0 file the figure shows."""
    out.append(f'<text x="{width - 16}" y="{y}" text-anchor="end" font-size="11" '
               f'{paint("f", "ink2")}>Qwen2.5-0.5B: Q8_0 converted here from the HF weights</text>')


def fig_kl_by_setup(models):
    """One row per model; each setup's mean KL with its 95% CI, log x."""
    width, left, right, top, row = 760, 150, 40, 70, 56
    height = top + row * len(models) + 50
    axis = LogAxis(-13, 0, left, width - right)
    out = svg_open(width, height, "Mean KL vs HF fp32, 129 prompts (log scale)",
                   "Mean KL divergence from HF fp32 for llama.cpp Q8, HF bf16 and "
                   "ONNX Runtime fp32, five models, with 95% confidence intervals")
    legend(out, [(n, s) for n, s in SETUPS.values()], 16, 50)
    q8_note(out, width, 50)
    bottom = top + row * len(models) - 10
    x_grid(out, axis, top - 6, bottom)
    out.append(f'<text x="{(left + width - right) / 2}" y="{height - 8}" text-anchor="middle" '
               f'{paint("f", "ink2")}>mean KL(reference ‖ setup) over prompts, log scale '
               "(lower = closer to fp32)</text>")
    for i, (data, short) in enumerate(models):
        y = top + row * i + row / 2 - 10
        out.append(f'<text x="{left - 12}" y="{y + 4:.1f}" text-anchor="end" '
                   f'font-weight="600" {paint("f", "ink")}>{escape(short)}</text>')
        for label, (name, slot) in SETUPS.items():
            if q8_label(data, label) not in data["setups"]:
                continue
            s = data["setups"][q8_label(data, label)]
            lo, hi = s["mean_kl_ci"]
            dot_with_ci(out, axis(s["mean_kl"]), axis(lo), axis(hi), y, slot,
                        f"{short}, {name}: mean KL {s['mean_kl']:.2e} "
                        f"(95% CI {lo:.2e} to {hi:.2e}), top-1 {s['top1']:.2f}")
            if i == 0:  # direct labels on the first row only
                # bf16 and Q8 sit close together: bf16's label ends at its
                # dot, Q8's starts at its dot, so the two never overlap.
                anchor = {"hf bf16 cpu": "end", "llama.cpp q8 cpu": "start"}.get(label, "middle")
                out.append(f'<text x="{axis(s["mean_kl"]):.1f}" y="{y - 12:.1f}" '
                           f'text-anchor="{anchor}" font-size="11" {paint("f", "ink2")}>'
                           f"{escape(name)}</text>")
    out.append("</svg>")
    return "\n".join(out) + "\n"


def fig_q8_by_category(models, key="setups", title_set="129 prompts"):
    """llama.cpp Q8 mean KL per category: one group of rows per category,
    one row per model (named in text), one colour, log x. key="varied" draws
    the varied prompt set instead."""
    rows_data = [(data, short) for data, short in models if key == "setups" or data.get("varied")]
    per_cat = (lambda d: d["setups"][d["q8_setup"]]["per_category"]) if key == "setups" \
        else (lambda d: d["varied"]["per_category"])
    cats = list(per_cat(rows_data[0][0]))
    width, left, right, top, line, gap = 760, 200, 40, 64, 15, 14
    height = top + len(cats) * (len(rows_data) * line + gap) + 40
    axis = LogAxis(-4, 0, left, width - right)
    out = svg_open(width, height, f"llama.cpp Q8: mean KL per prompt category, {title_set} "
                   "(log scale)", f"llama.cpp Q8 mean KL per prompt category for "
                   f"{len(rows_data)} models, {title_set}, with 95% confidence intervals")
    out.append(f'<text x="16" y="46" {paint("f", "ink2")}>dot = mean KL vs HF fp32, '
               "line = 95% confidence interval</text>")
    q8_note(out, width, 46)
    bottom = height - 40
    x_grid(out, axis, top - 6, bottom - 6)
    out.append(f'<text x="{(left + width - right) / 2}" y="{height - 6}" text-anchor="middle" '
               f'{paint("f", "ink2")}>mean KL over the category\'s prompts, log scale</text>')
    y = top
    for cat in cats:
        out.append(f'<text x="16" y="{y + 10:.1f}" font-weight="600" '
                   f'{paint("f", "ink")}>{escape(cat)}</text>')
        for data, short in rows_data:
            s = per_cat(data)[cat]
            lo, hi = s["mean_kl_ci"]
            yy = y + line / 2 + 2
            out.append(f'<text x="{left - 10}" y="{yy + 4:.1f}" text-anchor="end" '
                       f'font-size="11" {paint("f", "ink2")}>{escape(short)}</text>')
            dot_with_ci(out, axis(s["mean_kl"]), axis(lo), axis(hi), yy, "s1",
                        f"{short}, {cat} (n={s['prompts']}): mean KL {s['mean_kl']:.4f} "
                        f"(95% CI {lo:.4f} to {hi:.4f})", r=4)
            y += line
        y += gap
    out.append("</svg>")
    return "\n".join(out) + "\n"


def fig_layer_gap(models):
    """One panel per model: mean relative L2 per layer, one line per setup."""
    width, left, right, panel, gap, top = 760, 70, 150, 170, 50, 92
    height = top + len(models) * (panel + gap) + 10
    out = svg_open(width, height, "Hidden-state difference from HF fp32, by layer",
                   "Mean relative L2 difference from HF fp32 at every layer, for "
                   "llama.cpp Q8, HF bf16 and ONNX Runtime fp32, five models")
    legend(out, [(n, s) for n, s in SETUPS.values()], 16, 50)
    q8_note(out, width, 50)
    for i, (data, short) in enumerate(models):
        y0 = top + i * (panel + gap)
        yaxis = LogAxis(-7, 0, y0 + panel, y0)  # pixels grow downward
        layers = sorted(data["layers"][data["q8_setup"]])
        n = layers[-1]

        def xpos(layer, n=n):
            return left + (width - left - right) * layer / n

        out.append(f'<text x="{left}" y="{y0 - 8}" font-weight="600" {paint("f", "ink")}>'
                   f"{escape(short)} ({n} layers; key 0 = embeddings, "
                   f"key {n} = last layer after the final norm)</text>")
        for e in yaxis.ticks():
            yy = yaxis(10.0 ** e)
            out.append(f'<line x1="{left}" x2="{width - right}" y1="{yy:.1f}" y2="{yy:.1f}" '
                       f'{paint("k", "grid")} stroke-width="1"/>')
            out.append(f'<text x="{left - 8}" y="{yy + 4:.1f}" text-anchor="end" '
                       f'{paint("f", "ink2")}>1e{e}</text>')
        for tick in range(0, n + 1, 4):
            out.append(f'<text x="{xpos(tick):.1f}" y="{y0 + panel + 15}" text-anchor="middle" '
                       f'font-size="11" {paint("f", "ink2")}>{tick}</text>')
        end_labels = []  # (y, name), placed after the lines so they never overlap
        for label, (name, slot) in SETUPS.items():
            if q8_label(data, label) not in data["layers"]:
                continue
            pts = data["layers"][q8_label(data, label)]
            # Layer 0 can be exactly 0 (same embedding lookup): start at 1.
            keys = [k for k in sorted(pts) if pts[k] > 0]
            path = " ".join(f"{'M' if j == 0 else 'L'}{xpos(k):.1f},{yaxis(pts[k]):.1f}"
                            for j, k in enumerate(keys))
            tip = (f"{short}, {name}: mean relative L2 per layer, "
                   f"{min(pts[k] for k in keys):.1e} to {max(pts[k] for k in keys):.1e}")
            out.append(f"<g><title>{escape(tip)}</title>")
            out.append(f'<path d="{path}" fill="none" {paint("k", slot)} stroke-width="2" '
                       'stroke-linejoin="round"/>')
            out.append("</g>")
            end_labels.append([yaxis(pts[keys[-1]]) + 4, name])
        end_labels.sort()
        for j in range(1, len(end_labels)):  # at least 13 px between labels
            end_labels[j][0] = max(end_labels[j][0], end_labels[j - 1][0] + 13)
        for ly, name in end_labels:
            out.append(f'<text x="{xpos(n) + 8:.1f}" y="{ly:.1f}" font-size="11" '
                       f'{paint("f", "ink2")}>{escape(name)}</text>')
    out.append(f'<text x="{left + (width - left - right) / 2}" y="{height - 4}" '
               f'text-anchor="middle" {paint("f", "ink2")}>layer (last prompt token); '
               "y: mean relative L2 over 129 prompts, log scale</text>")
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main(out=OUT):
    """Write the summary and figures into `out` (default docs/figures)."""
    models = [(model_data(model_id), short) for model_id, short in MODELS]
    summary = []
    for data, short in models:
        summary.append({"name": short, **{k: v for k, v in data.items() if k != "layers"},
                        "layers": {label: {str(k): v for k, v in layers.items()}
                                   for label, layers in data["layers"].items()}})
    out.mkdir(parents=True, exist_ok=True)
    (out / "results_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    (out / "kl-by-setup.svg").write_text(fig_kl_by_setup(models), encoding="utf-8")
    (out / "q8-kl-by-category.svg").write_text(fig_q8_by_category(models), encoding="utf-8")
    if any(data.get("varied") for data, _ in models):
        (out / "q8-kl-varied-by-category.svg").write_text(
            fig_q8_by_category(models, key="varied", title_set="105 varied prompts"),
            encoding="utf-8")
    (out / "layer-gap.svg").write_text(fig_layer_gap(models), encoding="utf-8")
    for data, short in models:
        for label, s in data["setups"].items():
            print(f"{short:<18}{label:<22}mean KL {s['mean_kl']:.2e} "
                  f"[{s['mean_kl_ci'][0]:.2e}, {s['mean_kl_ci'][1]:.2e}]  "
                  f"top-1 {s['top1']:.2f} [{s['top1_ci'][0]:.2f}, {s['top1_ci'][1]:.2f}]  "
                  f"token match {s['token_match']:.2f}")
    print(f"saved {out}/results_summary.json and the SVG figures")


if __name__ == "__main__":
    main()
