"""Why does llama.cpp Q8's error differ between models? Exploratory, descriptive.

For each model this simulates llama.cpp's Q8_0 format on the HF weights and
measures properties that might explain how much Q8 changes the outputs:

  weights (read tensor by tensor from the model's safetensors files)
    Q8_0: each row is cut into blocks of 32 values; scale = max|x| / 127,
    stored as float16; each value becomes round(x / scale), in -127..127.
    Applied to every 2-D weight whose row length is a multiple of 32
    (embeddings and linear layers; norms and biases stay as they are). This
    approximates what the converter does: a real GGUF may keep a few tensors
    in higher precision.
    rel_error     ||W - Q8(W)|| / ||W||, per tensor
    block_ratio   max|x| / mean|x| inside each 32-value block (how spiky a
                  block is; a big ratio means small values get few levels)
    kurtosis      excess kurtosis of each tensor's values (heavy tails > 0)
  activations (from the saved HF fp32 run, last prompt token, 129 prompts)
    act_ratio     max|a| / mean|a| of each hidden state
    act_kurtosis  excess kurtosis of each hidden state
and puts them next to the measured llama.cpp mean KLs vs HF fp32 from each
model's results/<model>/correctness-extended.json: Q8_0, and the 16-bit GGUF
(F16, or BF16 for Granite) where it was run. The 16-bit value shows how far
llama.cpp already is from fp32 before any 8-bit rounding. The llama.cpp setups
are benchmark.analysis_config(model): for Qwen2.5-0.5B the files made here
from the HF weights; its official files' KLs are kept as "*_official".

Five models: nothing here can be tested statistically. Writes
docs/figures/q8_error_analysis.json and docs/figures/q8-error-analysis.svg.

Usage: python scripts/q8_error_analysis.py
"""
import json
from pathlib import Path

import benchmark as b
import numpy as np
from collect_runs import run_dir

from difftest.collect import load_run

MODELS = [("Qwen/Qwen2.5-0.5B-Instruct", "Qwen2.5-0.5B"),
          ("HuggingFaceTB/SmolLM2-360M-Instruct", "SmolLM2-360M"),
          ("ibm-granite/granite-4.0-350m", "Granite-4.0-350M"),
          ("EleutherAI/pythia-410m", "Pythia-410M"),
          ("openai-community/gpt2-medium", "GPT-2-Medium")]
BLOCK = 32
OUT = Path("docs/figures")


def q8_0(w):
    """llama.cpp Q8_0 round trip of a 2-D array (rows split into blocks of 32).
    Returns the reconstructed weights and each block's max/mean ratio."""
    # float32 keeps memory low on the large embedding matrices; the scale is
    # stored as float16 anyway, so float32 loses nothing that matters here.
    blocks = w.reshape(-1, BLOCK).astype(np.float32)
    amax = np.abs(blocks).max(axis=1, keepdims=True)
    scale = (amax / 127.0).astype(np.float16).astype(np.float32)  # stored as fp16
    q = np.clip(np.round(np.divide(blocks, scale, out=np.zeros_like(blocks),
                                   where=scale > 0)), -127, 127)
    mean_abs = np.abs(blocks).mean(axis=1)
    ratio = np.divide(amax[:, 0], mean_abs, out=np.zeros_like(mean_abs), where=mean_abs > 0)
    return (q * scale).reshape(w.shape), ratio


KURTOSIS_SAMPLE = 2_000_000  # larger tensors: a fixed random sample of values


def kurtosis(x):
    """Excess kurtosis (0 for a normal distribution, > 0 for heavy tails).
    For more than KURTOSIS_SAMPLE values a fixed random sample is used, to
    keep memory low."""
    x = np.asarray(x).ravel()
    if x.size > KURTOSIS_SAMPLE:
        x = x[np.random.default_rng(0).choice(x.size, KURTOSIS_SAMPLE, replace=False)]
    x = x.astype(np.float64)
    d = x - x.mean()
    var = (d ** 2).mean()
    return float((d ** 4).mean() / var ** 2 - 3.0) if var > 0 else 0.0


def weight_stats(model_id):
    """Q8_0 statistics over every quantisable 2-D weight, one tensor at a time."""
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    folder = Path(snapshot_download(model_id, allow_patterns=["*.safetensors"]))
    rows = []
    for file in sorted(folder.glob("*.safetensors")):
        with safe_open(file, framework="pt") as f:
            for name in f.keys():  # noqa: SIM118 (safe_open has keys() but is not iterable)
                t = f.get_tensor(name)
                if t.ndim != 2 or t.shape[1] % BLOCK or "norm" in name:
                    continue
                w = t.float().numpy()
                if "gpt2" in model_id and name.endswith(("c_attn.weight", "c_fc.weight",
                                                         "c_proj.weight")):
                    w = w.T  # GPT-2 stores linear weights transposed (Conv1D)
                    if w.shape[1] % BLOCK:
                        continue
                wq, ratio = q8_0(w)
                rows.append({"name": name, "size": int(w.size),
                             "rel_error": float(np.linalg.norm((w - wq).ravel())
                                                / np.linalg.norm(w.ravel())),
                             "block_ratio_mean": float(ratio.mean()),
                             "block_ratio_p99": float(np.percentile(ratio, 99)),
                             "kurtosis": kurtosis(w)})
    return rows


def activation_stats(model_id):
    """Spikiness of the saved HF fp32 hidden states (last prompt token)."""
    b.use_model(model_id, "")
    ref = load_run(run_dir("hf fp32 cpu", "extended"))
    ratios, kurts = [], []
    for r in ref.records:
        acts = r.activations
        for layer in sorted(acts)[1:-1]:  # hidden layers: not embeddings, not final norm
            a = np.abs(acts[layer].astype(np.float64))
            ratios.append(a.max() / a.mean())
            kurts.append(kurtosis(acts[layer]))
    return {"act_ratio_median": float(np.median(ratios)),
            "act_ratio_p99": float(np.percentile(ratios, 99)),
            "act_kurtosis_median": float(np.median(kurts))}


def summarise(rows):
    """Size-weighted means over tensors, plus the worst tensor."""
    size = np.array([r["size"] for r in rows], dtype=np.float64)

    def wmean(key):
        return float(np.sum(size * [r[key] for r in rows]) / size.sum())

    worst = max(rows, key=lambda r: r["rel_error"])
    return {"tensors": len(rows), "rel_error": wmean("rel_error"),
            "block_ratio_mean": wmean("block_ratio_mean"),
            "block_ratio_p99": float(np.median([r["block_ratio_p99"] for r in rows])),
            "kurtosis_median": float(np.median([r["kurtosis"] for r in rows])),
            "kurtosis_max": float(max(r["kurtosis"] for r in rows)),
            "worst_tensor": worst["name"], "worst_rel_error": worst["rel_error"]}


def figure(result):
    """One small panel per statistic: the statistic (x) against Q8 mean KL (y)."""
    from html import escape

    from results_figures import LogAxis, paint, q8_note, svg_open
    stats = [("rel_error", "weight rel. error after Q8_0"),
             ("block_ratio_mean", "weight block max/mean"),
             ("kurtosis_median", "weight kurtosis (median)"),
             ("act_ratio_median", "activation max/mean (median)")]
    width, panel_w, panel_h, top, left = 800, 160, 170, 84, 60
    height = top + panel_h + 70
    out = svg_open(width, height, "Q8 error vs model properties (5 models; descriptive only)",
                   "Four scatter panels: weight and activation statistics against measured "
                   "llama.cpp Q8 mean KL for five models")
    ky = LogAxis(-3, -1, top + panel_h, top)  # KL 1e-3 .. 1e-1, log
    for i, (key, label) in enumerate(stats):
        x0 = left + i * (panel_w + 15)
        xs = [m[key] for m in result["models"].values()]
        lo, hi = min(xs), max(xs)
        pad = (hi - lo) * 0.15 or abs(hi) * 0.1 or 1.0

        def x(v, x0=x0, lo=lo, hi=hi, pad=pad):
            return x0 + panel_w * (v - lo + pad) / (hi - lo + 2 * pad)

        for e in ky.ticks():
            out.append(f'<line x1="{x0}" x2="{x0 + panel_w}" y1="{ky(10.0 ** e):.1f}" '
                       f'y2="{ky(10.0 ** e):.1f}" {paint("k", "grid")} stroke-width="1"/>')
            if i == 0:
                out.append(f'<text x="{x0 - 6}" y="{ky(10.0 ** e) + 4:.1f}" text-anchor="end" '
                           f'{paint("f", "ink2")}>1e{e}</text>')
        out.append(f'<text x="{x0 + panel_w / 2}" y="{top + panel_h + 18}" text-anchor="middle" '
                   f'font-size="11" {paint("f", "ink2")}>{escape(label)}</text>')
        out.append(f'<text x="{x0 + panel_w / 2}" y="{top + panel_h + 32}" text-anchor="middle" '
                   f'font-size="10" {paint("f", "muted")}>{lo:.3g} to {hi:.3g}</text>')
        for name, m in result["models"].items():
            cx, cy = x(m[key]), ky(m["q8_mean_kl"])
            tip = f"{name}: {label} {m[key]:.4g}, Q8 KL {m['q8_mean_kl']:.4f}"
            # Labels go above the dots, except GPT-2's and SmolLM2's: those
            # sit just above another model's dot, so they go below theirs.
            ly = cy + 14 if name.startswith(("GPT", "SmolLM2")) else cy - 6
            out.append(f'<g><title>{escape(tip)}'
                       f'</title><circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.5" {paint("f", "s1")} '
                       f'stroke="#fcfcfb" stroke-width="2"/>'
                       f'<text x="{cx + 6:.1f}" y="{ly:.1f}" font-size="10" '
                       f'{paint("f", "ink2")}>{escape(name.split("-")[0])}</text></g>')
    out.append(f'<text x="16" y="48" {paint("f", "ink2")}>y: llama.cpp Q8_0 mean KL vs HF '
               "fp32 (129 prompts, log scale). x: the statistic named under each panel.</text>")
    out.append(f'<text x="16" y="66" {paint("f", "ink2")}>One dot per model. With five '
               "models, no pattern here is statistically meaningful.</text>")
    q8_note(out, width, height - 8)  # bottom strip: the title and notes fill the top
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main():
    result = {"block": BLOCK, "models": {}}
    for model_id, short in MODELS:  # one model's weights at a time
        print(f"{short} ...", flush=True)
        row = summarise(weight_stats(model_id)) | activation_stats(model_id)
        b.use_model(model_id, "")
        corr_file = b.results_dir() / "correctness-extended.json"
        corr = {r["config"]: r["mean_kl"] for r in
                json.loads(corr_file.read_text(encoding="utf-8"))["results"]}
        row["q8_setup"] = b.analysis_config(model_id)
        row["q8_mean_kl"] = corr[row["q8_setup"]]
        row["f16_mean_kl"] = corr.get(b.analysis_config(model_id, "f16"))  # None if not run
        if row["q8_setup"] != "llama.cpp q8 cpu":  # official files, for comparison
            row["q8_mean_kl_official"] = corr["llama.cpp q8 cpu"]
            row["f16_mean_kl_official"] = corr.get("llama.cpp f16 cpu")
        row["kl_source"] = str(corr_file)
        result["models"][short] = row
        print(f"  {row}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "q8_error_analysis.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    (OUT / "q8-error-analysis.svg").write_text(figure(result), encoding="utf-8")
    print(f"saved {OUT}/q8_error_analysis.json and q8-error-analysis.svg")


if __name__ == "__main__":
    main()
