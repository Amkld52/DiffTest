"""Speed against correctness: the best trade-offs, as a table and one chart.

Reads results/<model>/benchmark.json and correctness.json and writes
results/<model>/pareto.md   table: speed, KL, x noise floor, top-1, front?
results/<model>/pareto.svg  chart: tokens/s against mean KL (log scale)

The noise floor is the largest mean KL among setups that use the reference's
own precision on other hardware or another engine (fp32 GPU, ONNX fp32): a
difference that small is rounding, not a change in behaviour. The Pareto
front is the set of setups that nothing else beats on both speed and
correctness (difftest.bench.pareto_front). Official GGUF setups holding
different weights from the HF model (benchmark.different_weights: Qwen2.5)
take no part in the front: they do not compare engines. They are still
shown, as hollow grey points labelled "different weights", and the table
says "left out (different weights)" for them.

--prompt-set extended reads correctness-extended.json and writes
pareto-extended.md / .svg (speed comes from the same benchmark.json).

Usage: python scripts/pareto.py [--model ... --gguf ...] [--prompt-set extended]
"""
import argparse
import json
import math
import sys
from html import escape
from pathlib import Path

import benchmark as b
from collect_runs import add_prompt_set_arg, suffix

from difftest.bench import pareto_front

FLOOR_CONFIGS = ["hf fp32 cuda", "onnxruntime fp32 cpu"]
STACK_COLORS = {"hf": 1, "llamacpp": 2, "onnx": 3}  # categorical slot per stack
STACK_NAMES = {"hf": "Hugging Face", "llamacpp": "llama.cpp", "onnx": "ONNX Runtime"}
# Chart colours (validated reference palette, slots 1-5): light theme, and dark-theme
# steps chosen for the dark surface, not an automatic inversion.
LIGHT = {"surface": "#fcfcfb", "ink": "#0b0b0b", "ink2": "#52514e", "muted": "#898781",
         "grid": "#e1e0d9", "axis": "#c3c2b7", "band": "#e8efe3",
         "s1": "#2a78d6", "s2": "#eb6834", "s3": "#1baf7a", "s4": "#eda100", "s5": "#e87ba4"}
DARK = {"surface": "#1a1a19", "ink": "#f0efec", "ink2": "#c3c2b7", "muted": "#898781",
        "grid": "#2c2c2a", "axis": "#383835", "band": "#1f2a1c",
        "s1": "#3987e5", "s2": "#d95926", "s3": "#199e70", "s4": "#c98500", "s5": "#d55181"}


def shown_name(config):
    """The configuration name as shown, labelled if it compares different weights
    (benchmark.different_weights: an official Qwen GGUF)."""
    if b.different_weights(b.MODEL, config):
        return f"{config} (official GGUF, different weights)"
    return config


def build_points(bench, corr):
    """One point per configuration that has both a speed and a correctness
    result. The reference is included with KL 0 (it is what the others are
    compared against)."""
    speed = {r["config"]: r for r in bench["results"]}
    reference = {"config": corr["reference"], "mean_kl": 0.0, "max_kl": 0.0,
                 "top1": 1.0, "token_match": 1.0}
    points = []
    for q in [reference, *corr["results"]]:
        s = speed.get(q["config"])
        if s is None:
            continue
        points.append({"config": q["config"], "stack": b.CONFIGS[q["config"]][0],
                       "tokens_per_s": s["tokens_per_s"],
                       "tokens_per_s_min": s.get("tokens_per_s_min", s["tokens_per_s"]),
                       "tokens_per_s_max": s.get("tokens_per_s_max", s["tokens_per_s"]),
                       "mean_kl": q["mean_kl"], "max_kl": q["max_kl"],
                       "top1": q["top1"], "token_match": q["token_match"],
                       # 95% intervals, when correctness.py computed them
                       "mean_kl_ci": q.get("mean_kl_ci"), "top1_ci": q.get("top1_ci"),
                       "different_weights": b.different_weights(b.MODEL, q["config"])})
    return points


def front_of(points, floor):
    """The Pareto front of the points that compare engines on the same weights.
    KL at or below the noise floor counts as equal: rounding must not decide
    which of two equally correct setups is the better trade-off."""
    return pareto_front([p for p in points if not p["different_weights"]],
                        tolerance=floor or 0.0)


def noise_floor(points):
    """Largest mean KL among the same-precision setups, or None if absent.
    The reference itself (KL 0 by definition) never counts."""
    floor = [p["mean_kl"] for p in points
             if p["config"] in FLOOR_CONFIGS and p["mean_kl"] > 0]
    return max(floor) if floor else None


def times_floor(kl, floor):
    """How many times the noise floor, as a readable power of ten."""
    if kl == 0:
        return "reference"
    if not floor:
        return "-"
    ratio = kl / floor
    if ratio < 10:
        return f"{ratio:.1f}x"
    return f"10^{math.log10(ratio):.0f}x"


def ci(interval, fmt):
    """' [low, high]' for a table cell, or '' when there is no interval."""
    if not interval:
        return ""
    return f" [{interval[0]:{fmt}}, {interval[1]:{fmt}}]"


def render_markdown(model, reference, points, front, floor, runs):
    names = {p["config"] for p in front}
    lines = [f"# Speed vs correctness: {model}", "",
             f"Reference: {reference}. Noise floor (largest mean KL of "
             f"{', '.join(FLOOR_CONFIGS)}): {floor:.2e}." if floor else
             f"Reference: {reference}. Noise floor: not measured on this "
             "machine (no same-precision setup besides the reference).", "",
             f"Speed: median over {runs} run(s), range = slowest to fastest run.", "",
             "| config | tokens/s | range | mean KL | x noise floor | top-1 | token match | best trade-off |",
             "|---|---|---|---|---|---|---|---|"]
    for p in sorted(points, key=lambda p: p["tokens_per_s"], reverse=True):
        on = ("left out (different weights)" if p["different_weights"]
              else "yes" if p["config"] in names else "")
        lines.append(f"| {shown_name(p['config'])} | {p['tokens_per_s']} | "
                     f"{p['tokens_per_s_min']}-{p['tokens_per_s_max']} | "
                     f"{p['mean_kl']:.2e}{ci(p['mean_kl_ci'], '.2e')} | "
                     f"{times_floor(p['mean_kl'], floor)} | "
                     f"{p['top1']:.2f}{ci(p['top1_ci'], '.2f')} | {p['token_match']:.2f} | "
                     f"{on} |")
    if any(p["mean_kl_ci"] for p in points):
        lines += ["", "Square brackets: 95% bootstrap confidence interval over prompts."]
    lines += ["", ("Best trade-off = no other setup is both at least as fast and at "
              "least as correct (by mean KL; KL at or below the noise floor counts as "
              "equal). Speeds whose ranges overlap cannot be told apart.")]
    if any(p["different_weights"] for p in points):
        lines += ["", ("Official GGUF files marked \"different weights\" hold other weights "
                       "than the HF model (docs/gguf_provenance.md). They are listed, and drawn "
                       "as hollow grey points, but take no part in the best trade-offs.")]
    return "\n".join(lines) + "\n"


def render_svg(model, points, front, floor, width=760, height=460):
    """A self-contained SVG scatter: tokens/s (x) against mean KL (y, log)."""
    left, right, top, bottom = 72, 24, 40, 56
    pw, ph = width - left - right, height - top - bottom
    xmax = max(p["tokens_per_s_max"] for p in points) * 1.12
    kls = [p["mean_kl"] for p in points if p["mean_kl"] > 0]
    ylo = math.floor(math.log10(min(kls))) - 1
    yhi = max(0, math.ceil(math.log10(max(kls))))

    def plot_kl(p):
        """KL 0 (the reference) cannot sit on a log scale: draw it on the
        bottom edge, where the label says it is the reference."""
        return max(p["mean_kl"], 10.0 ** ylo)

    def x(v):
        return left + pw * v / xmax

    def y(v):
        return top + ph * (yhi - math.log10(v)) / (yhi - ylo)

    def paint(kind, role):
        """A light-theme colour written on the element itself (so the chart
        renders in any SVG viewer), plus a class that dark mode overrides."""
        attr = "fill" if kind == "f" else "stroke"
        return f'{attr}="{LIGHT[role]}" class="{kind}-{role}"'

    def hollow(cx, cy, r):
        """A grey ring: surface fill, muted outline (one class attribute for both)."""
        return (f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="{LIGHT["surface"]}" '
                f'stroke="{LIGHT["muted"]}" class="f-surface k-muted" stroke-width="1.5"/>')

    dark_css = "".join(f".f-{r}{{fill:{c}}}.k-{r}{{stroke:{c}}}" for r, c in DARK.items())
    out = [(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
            f'width="{width}" height="{height}" role="img" '
            f'aria-label="Tokens per second against mean KL divergence for {escape(model)}">'),
           "<style>",
           "text{font-family:system-ui,-apple-system,'Segoe UI',sans-serif;font-size:12px}",
           f"@media (prefers-color-scheme: dark){{{dark_css}}}",
           "</style>",
           f'<rect width="{width}" height="{height}" {paint("f", "surface")}/>',
           (f'<text x="{left}" y="22" font-size="14" font-weight="600" {paint("f", "ink")}>'
            f"Speed vs correctness: {escape(model)}</text>")]
    # Noise-floor band: everything at or below the floor is rounding noise.
    if floor:
        yf = y(floor)
        out.append(f'<rect x="{left}" y="{yf:.1f}" width="{pw}" height="{top + ph - yf:.1f}" '
                   f'{paint("f", "band")}/>')
        # Short caption at the band's top-left; the legend explains it.
        out.append(f'<text x="{left + 6}" y="{yf + 13:.1f}" font-size="11" '
                   f'{paint("f", "muted")}>noise floor</text>')
    # Grid and y labels at each power of ten (every other one if crowded).
    step = 1 if yhi - ylo <= 8 else 2
    for e in range(ylo, yhi + 1, step):
        yy = y(10.0 ** e)
        out.append(f'<line x1="{left}" x2="{left + pw}" y1="{yy:.1f}" y2="{yy:.1f}" '
                   f'{paint("k", "grid")} stroke-width="1"/>')
        out.append(f'<text x="{left - 8}" y="{yy + 4:.1f}" text-anchor="end" '
                   f'{paint("f", "ink2")}>1e{e}</text>')
    # x ticks
    xstep = 10 if xmax <= 80 else 20
    for v in range(0, int(xmax) + 1, xstep):
        out.append(f'<text x="{x(v):.1f}" y="{top + ph + 18}" text-anchor="middle" '
                   f'{paint("f", "ink2")}>{v}</text>')
    out.append(f'<line x1="{left}" x2="{left + pw}" y1="{top + ph}" y2="{top + ph}" '
               f'{paint("k", "axis")} stroke-width="1"/>')
    out.append(f'<text x="{left + pw / 2}" y="{height - 14}" text-anchor="middle" '
               f'{paint("f", "ink2")}>generated tokens per second (higher is faster)</text>')
    out.append(f'<text x="18" y="{top + ph / 2}" text-anchor="middle" '
               f'transform="rotate(-90 18 {top + ph / 2})" {paint("f", "ink2")}>'
               "mean KL vs reference (log, lower is more correct)</text>")
    # Pareto front as a staircase: from each front point, nothing below-right exists.
    fr = sorted(front, key=lambda p: p["tokens_per_s"])
    if len(fr) > 1:
        path = [f"M{x(fr[0]['tokens_per_s']):.1f},{y(plot_kl(fr[0])):.1f}"]
        for p in fr[1:]:
            path.append(f"H{x(p['tokens_per_s']):.1f}V{y(plot_kl(p)):.1f}")
        out.append(f'<path d="{"".join(path)}" fill="none" {paint("k", "ink2")} '
                   'stroke-width="2" stroke-dasharray="5 4"/>')
    # Points: speed range bar, ring, marker, direct label, native tooltip.
    on_front = {p["config"] for p in front}
    for p in sorted(points, key=lambda p: p["tokens_per_s"]):
        cx, cy = x(p["tokens_per_s"]), y(plot_kl(p))
        # different weights: grey ("muted"), hollow, not part of the front
        series = "muted" if p["different_weights"] else f"s{STACK_COLORS[p['stack']]}"
        tip = (f"{shown_name(p['config'])}: {p['tokens_per_s']} tokens/s "
               f"({p['tokens_per_s_min']}-{p['tokens_per_s_max']}), mean KL "
               f"{p['mean_kl']:.2e}, top-1 {p['top1']:.2f}")
        out.append(f"<g><title>{escape(tip)}</title>")
        out.append(f'<line x1="{x(p["tokens_per_s_min"]):.1f}" x2="{x(p["tokens_per_s_max"]):.1f}" '
                   f'y1="{cy:.1f}" y2="{cy:.1f}" {paint("k", series)} stroke-width="2" '
                   'stroke-linecap="round" opacity="0.6"/>')
        r = 6 if p["config"] in on_front else 4.5
        if p["different_weights"]:
            out.append(hollow(cx, cy, r))
        else:
            out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" {paint("f", series)} '
                       f'stroke="{LIGHT["surface"]}" stroke-width="2"/>')
        style = (f'font-weight="600" {paint("f", "ink")}' if p["config"] in on_front
                 else paint("f", "ink2"))
        label = shown_name(p["config"]) + (" (reference)" if p["mean_kl"] == 0 else "")
        out.append(f'<text x="{cx + 9:.1f}" y="{cy - 7:.1f}" {style}>{escape(label)}</text>')
        out.append("</g>")
    # Legend: stacks present, plus the front line, in the empty left-middle.
    lx, ly = left + 16, top + ph * 0.36
    stacks = [s for s in STACK_COLORS if any(p["stack"] == s for p in points)]
    for i, s in enumerate(stacks):
        out.append(f'<circle cx="{lx + 6}" cy="{ly + 16 * i}" r="5" '
                   f'{paint("f", "s" + str(STACK_COLORS[s]))}/>')
        out.append(f'<text x="{lx + 16}" y="{ly + 16 * i + 4}" {paint("f", "ink2")}>'
                   f"{STACK_NAMES[s]}</text>")
    yl = ly + 16 * len(stacks)
    out.append(f'<line x1="{lx}" x2="{lx + 12}" y1="{yl}" y2="{yl}" {paint("k", "ink2")} '
               'stroke-width="2" stroke-dasharray="5 4"/>')
    out.append(f'<text x="{lx + 16}" y="{yl + 4}" {paint("f", "ink2")}>best trade-offs</text>')
    if any(p["different_weights"] for p in points):
        yl += 16
        out.append(hollow(lx + 6, yl, 4.5))
        out.append(f'<text x="{lx + 16}" y="{yl + 4}" {paint("f", "ink2")}>'
                   "official GGUF, different weights (not in the front)</text>")
    if floor:
        yb = yl + 16
        out.append(f'<rect x="{lx}" y="{yb - 5}" width="12" height="10" {paint("f", "band")}/>')
        out.append(f'<text x="{lx + 16}" y="{yb + 4}" {paint("f", "ink2")}>'
                   "noise floor (same precision, other hardware or engine)</text>")
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main():
    parser = argparse.ArgumentParser()
    b.add_model_args(parser)
    add_prompt_set_arg(parser)
    parser.add_argument("--bench-file", default="benchmark.json",
                        help="speed file in results/<model>/; a name like "
                             "benchmark-variants.json adds '-variants' to the outputs")
    args = parser.parse_args()
    b.use_model(args.model, args.gguf)
    folder = b.results_dir()
    tag = suffix(args.prompt_set)  # which correctness file to read
    out_tag = tag  # output names; another speed file gets its own outputs
    if args.bench_file != "benchmark.json":  # keep the default outputs untouched
        out_tag += "-" + Path(args.bench_file).stem.removeprefix("benchmark-")
    try:
        bench = json.loads((folder / args.bench_file).read_text(encoding="utf-8"))
        corr = json.loads((folder / f"correctness{tag}.json").read_text(encoding="utf-8"))
    except FileNotFoundError as err:
        sys.exit(f"missing {err.filename}: run benchmark.py and correctness.py first")
    points = build_points(bench, corr)
    if not points:
        sys.exit("no configuration has both a speed and a correctness result")
    floor = noise_floor(points)
    front = front_of(points, floor)
    (folder / f"pareto{out_tag}.md").write_text(
        render_markdown(b.MODEL, corr["reference"], points, front, floor,
                        bench.get("runs", 1)), encoding="utf-8")
    (folder / f"pareto{out_tag}.svg").write_text(render_svg(b.MODEL, points, front, floor),
                                       encoding="utf-8")
    print((folder / f"pareto{out_tag}.md").read_text(encoding="utf-8"))
    print(f"saved {folder / f'pareto{out_tag}.md'} and {folder / f'pareto{out_tag}.svg'}")


if __name__ == "__main__":
    main()
