"""Speed and memory of each stack / precision on the same prompts.

Each configuration runs in its own Python process, so memory numbers do not
leak from one configuration into the next. For every configuration we measure:
  load_s          - time to load the model
  latency_ms      - one forward pass over a prompt (get_logits), median
  tokens_per_s    - greedy generation speed, new tokens per second
  peak_ram_mb     - highest memory the whole process used (CPU RAM)
  peak_gpu_mb     - highest GPU memory PyTorch allocated (HF on CUDA only)
Results are printed and saved to results/<model>/benchmark.json. This only measures
speed; whether a configuration is correct enough is decided elsewhere.

Usage: python scripts/benchmark.py            (all configurations)
       python scripts/benchmark.py --only "hf fp16 cuda"
       python scripts/benchmark.py --only "hf fp32 cpu,llama.cpp q8 cpu"
       python scripts/benchmark.py --runs 3 --model Qwen/Qwen2.5-1.5B-Instruct \\
           --gguf models/qwen2.5-1.5b-instruct-q8_0.gguf
(--only also overwrites the benchmark.json, with just those rows.)
The first ONNX run includes the one-off export, so its load time and RAM are
much higher than later runs.
"""
import argparse
import json
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
GGUF = "models/qwen2.5-0.5b-instruct-q8_0.gguf"
PROMPTS = [
    "The capital of France is",
    "def add(a, b):\n    return",
    "2 + 2 =",
    "Water boils at a temperature of",
    "भारत की राजधानी है",
]
N_NEW = 32
REPEATS = 3  # timings are the median of this many runs, after one warm-up



def use_model(model, gguf):
    """Point every configuration at another model (e.g. the 1.5B one)."""
    global MODEL, GGUF
    MODEL, GGUF = model, gguf


def results_dir():
    """results/<model>/: each model keeps its own benchmark, runs and scores."""
    return Path("results") / MODEL.replace("/", "--")


def add_model_args(parser):
    """--model / --gguf, shared by the benchmark, collection and analysis."""
    parser.add_argument("--model", default=MODEL, help="Hugging Face model id")
    parser.add_argument("--gguf", default=GGUF, help="matching llama.cpp Q8 file")


# label -> (stack, load options). GPU rows are skipped when there is no CUDA.
CONFIGS = {
    "hf fp32 cpu": ("hf", {"precision": "fp32", "device": "cpu"}),
    # Same weights and precision as the reference, other hardware: its
    # distance from the reference is the noise floor.
    "hf fp32 cuda": ("hf", {"precision": "fp32", "device": "cuda"}),
    "hf fp16 cuda": ("hf", {"precision": "fp16", "device": "cuda"}),
    "hf int8 cuda": ("hf", {"precision": "int8", "device": "cuda"}),
    "hf int4 cuda": ("hf", {"precision": "int4", "device": "cuda"}),
    "llama.cpp q8 cpu": ("llamacpp", {}),
    # Every layer on the GPU; needs llama-cpp-python built with CUDA
    # (docs/gpu_run.md). "device" only labels the run for the scripts.
    "llama.cpp q8 cuda": ("llamacpp", {"n_gpu_layers": -1, "device": "cuda"}),
    "onnxruntime fp32 cpu": ("onnx", {}),
    # More llama.cpp GGUF precisions, one file per model in GGUF_VARIANTS.
    # A model without the file listed simply skips the setup.
    "llama.cpp f16 cpu": ("llamacpp", {"variant": "f16"}),
    "llama.cpp q6_k cpu": ("llamacpp", {"variant": "q6_k"}),
    "llama.cpp q5_k_m cpu": ("llamacpp", {"variant": "q5_k_m"}),
    "llama.cpp q4_k_m cpu": ("llamacpp", {"variant": "q4_k_m"}),
    # GGUF converted from the HF weights here with llama.cpp's own script
    # (docs/qwen_16bit_gap.md); only listed for models that have such a file.
    "llama.cpp f16 selfconv cpu": ("llamacpp", {"variant": "f16_selfconv"}),
    # The same file quantized here by llama.cpp's own quantizer (quantize_gguf.py).
    "llama.cpp q8 selfconv cpu": ("llamacpp", {"variant": "q8_0_selfconv"}),
    "llama.cpp q6_k selfconv cpu": ("llamacpp", {"variant": "q6_k_selfconv"}),
    "llama.cpp q5_k_m selfconv cpu": ("llamacpp", {"variant": "q5_k_m_selfconv"}),
    "llama.cpp q4_k_m selfconv cpu": ("llamacpp", {"variant": "q4_k_m_selfconv"}),
}

# model -> variant -> (GGUF file, precision as stored in the file). Sources:
# the publisher's GGUF repo where it has the file (Qwen, Granite), otherwise a
# widely used quantiser (bartowski for SmolLM2, mradermacher for Pythia and
# GPT-2). Granite publishes a BF16 file, not F16, so its "f16" setup is BF16.
GGUF_VARIANTS = {
    "Qwen/Qwen2.5-0.5B-Instruct": {
        "f16": ("models/qwen2.5-0.5b-instruct-fp16.gguf", "f16"),
        "q6_k": ("models/qwen2.5-0.5b-instruct-q6_k.gguf", "q6_k"),
        "q5_k_m": ("models/qwen2.5-0.5b-instruct-q5_k_m.gguf", "q5_k_m"),
        "q4_k_m": ("models/qwen2.5-0.5b-instruct-q4_k_m.gguf", "q4_k_m"),
        "f16_selfconv": ("models/qwen2.5-0.5b-instruct-f16-selfconv.gguf", "f16"),
        "q8_0_selfconv": ("models/qwen2.5-0.5b-instruct-q8_0-selfconv.gguf", "q8_0"),
        "q6_k_selfconv": ("models/qwen2.5-0.5b-instruct-q6_k-selfconv.gguf", "q6_k"),
        "q5_k_m_selfconv": ("models/qwen2.5-0.5b-instruct-q5_k_m-selfconv.gguf", "q5_k_m"),
        "q4_k_m_selfconv": ("models/qwen2.5-0.5b-instruct-q4_k_m-selfconv.gguf", "q4_k_m")},
    "HuggingFaceTB/SmolLM2-360M-Instruct": {
        "f16": ("models/SmolLM2-360M-Instruct-f16.gguf", "f16"),
        "q6_k": ("models/SmolLM2-360M-Instruct-Q6_K.gguf", "q6_k"),
        "q5_k_m": ("models/SmolLM2-360M-Instruct-Q5_K_M.gguf", "q5_k_m"),
        "q4_k_m": ("models/SmolLM2-360M-Instruct-Q4_K_M.gguf", "q4_k_m")},
    "ibm-granite/granite-4.0-350m": {
        "f16": ("models/granite-4.0-350m-bf16.gguf", "bf16"),
        "q6_k": ("models/granite-4.0-350m-Q6_K.gguf", "q6_k"),
        "q5_k_m": ("models/granite-4.0-350m-Q5_K_M.gguf", "q5_k_m"),
        "q4_k_m": ("models/granite-4.0-350m-Q4_K_M.gguf", "q4_k_m")},
    "EleutherAI/pythia-410m": {
        "f16": ("models/pythia-410m.f16.gguf", "f16"),
        "q6_k": ("models/pythia-410m.Q6_K.gguf", "q6_k"),
        "q5_k_m": ("models/pythia-410m.Q5_K_M.gguf", "q5_k_m"),
        "q4_k_m": ("models/pythia-410m.Q4_K_M.gguf", "q4_k_m")},
    "openai-community/gpt2-medium": {
        "f16": ("models/gpt2-medium.f16.gguf", "f16"),
        "q6_k": ("models/gpt2-medium.Q6_K.gguf", "q6_k"),
        "q5_k_m": ("models/gpt2-medium.Q5_K_M.gguf", "q5_k_m"),
        "q4_k_m": ("models/gpt2-medium.Q4_K_M.gguf", "q4_k_m")},
}

# Qwen2.5-0.5B's official GGUF files hold different weights from the HF
# release (docs/gguf_provenance.md). The analyses that compare llama.cpp with
# HF therefore use, for this model, the files converted here from the HF
# weights; every other model's GGUFs hold its HF weights.
SELFCONV_MODELS = {"Qwen/Qwen2.5-0.5B-Instruct"}


# Models whose official GGUF files hold different weights from the HF model
# (docs/gguf_provenance.md), so their official llama.cpp setups do not compare
# engines and are kept out of the recommender by default.
OFFICIAL_GGUF_DIFFERS = {"Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"}


def different_weights(model_id, config):
    """True for an official-GGUF llama.cpp setup of a model in OFFICIAL_GGUF_DIFFERS."""
    return (model_id in OFFICIAL_GGUF_DIFFERS and config.startswith("llama.cpp")
            and "selfconv" not in config)


def analysis_config(model_id, kind="q8"):
    """The llama.cpp setup (kind "q8" or "f16") the analyses use for a model:
    the self-converted file for models in SELFCONV_MODELS, else the usual one."""
    selfconv = " selfconv" if model_id in SELFCONV_MODELS else ""
    return f"llama.cpp {kind}{selfconv} cpu"


def gguf_file(label):
    """(GGUF path, precision) for a llama.cpp setup of the current model.
    The q8 setups use --gguf; the others look up GGUF_VARIANTS."""
    variant = CONFIGS[label][1].get("variant")
    if variant is None:
        return GGUF, "q8_0"
    try:
        return GGUF_VARIANTS[MODEL][variant]
    except KeyError:
        raise FileNotFoundError(f"no {variant} GGUF listed for {MODEL} "
                                "in GGUF_VARIANTS (scripts/benchmark.py)") from None


def available(label):
    """False for a llama.cpp setup whose GGUF file is not on disk (or not
    listed for this model), so callers can skip it with a message."""
    if CONFIGS[label][0] != "llamacpp":
        return True
    try:
        return Path(gguf_file(label)[0]).exists()
    except FileNotFoundError:
        return False


def make_runner(label):
    """An unloaded runner for a configuration, plus what to pass to load().
    Shared with correctness.py so both measure exactly the same setups."""
    stack, options = CONFIGS[label]
    if stack == "hf":
        from difftest.runners.hf import HFRunner
        return HFRunner(), MODEL, options
    if stack == "llamacpp":
        from difftest.runners.llamacpp import LlamaCppRunner
        # "variant" only picks the file; the runner does not take it.
        load_options = {k: v for k, v in options.items() if k != "variant"}
        return LlamaCppRunner(), gguf_file(label)[0], load_options
    from difftest.runners.onnxrt import OnnxRuntimeRunner
    return OnnxRuntimeRunner(), MODEL, options


def measure(label):
    """Runs inside the child process: benchmark one configuration."""
    from difftest.bench import measure_speed, peak_memory

    runner, model_id, options = make_runner(label)
    start = time.perf_counter()
    runner.load(model_id, **options)
    load_s = time.perf_counter() - start
    speed = measure_speed(runner, PROMPTS, max_new_tokens=N_NEW, repeats=REPEATS)
    memory = peak_memory()
    on_gpu = options.get("device") == "cuda"
    return {
        "config": label,
        "load_s": round(load_s, 2),
        "latency_ms": round(speed["latency_ms"], 1),
        "tokens_per_s": round(speed["tokens_per_s"], 1),
        "new_tokens": speed["new_tokens"],
        "peak_ram_mb": round(memory["peak_ram_mb"]),
        "peak_gpu_mb": (round(memory["peak_gpu_mb"])
                        if on_gpu and memory["peak_gpu_mb"] is not None else None),
    }


def combine(runs):
    """Merge several runs of one configuration: the median of each number,
    plus the slowest and fastest tokens/s so the spread is visible."""
    row = {"config": runs[0]["config"], "runs": len(runs)}
    for key in ["load_s", "latency_ms", "tokens_per_s", "new_tokens",
                "peak_ram_mb", "peak_gpu_mb"]:
        values = [r[key] for r in runs if r[key] is not None]
        row[key] = round(statistics.median(values), 1) if values else None
    speeds = [r["tokens_per_s"] for r in runs]
    row["tokens_per_s_min"], row["tokens_per_s_max"] = min(speeds), max(speeds)
    return row


def merge(old, new):
    """The old benchmark file with the newly measured setups replaced. Refuses
    to mix different models, prompts or numbers of runs."""
    for key in ["model", "prompts", "new_tokens", "repeats", "runs"]:
        if old.get(key) != new.get(key):
            raise SystemExit(f"cannot merge: {key} differs ({old.get(key)!r} vs {new.get(key)!r})")
    measured = {r["config"] for r in new["results"]}
    return {**new,
            "results": [r for r in old["results"] if r["config"] not in measured] + new["results"],
            "raw": [r for r in old.get("raw", []) if r["config"] not in measured] + new["raw"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", help="comma-separated configurations to run")
    parser.add_argument("--runs", type=int, default=1,
                        help="fresh processes per configuration; speed varies "
                             "between runs, so use 3+ before comparing speeds")
    parser.add_argument("--bench-file", default="benchmark.json",
                        help="output file name in results/<model>/ (e.g. "
                             "benchmark-variants.json, to keep benchmark.json)")
    parser.add_argument("--merge", action="store_true",
                        help="keep the other setups already in the output file and "
                             "replace only the ones measured now (to measure one setup "
                             "per command)")
    parser.add_argument("--child", help=argparse.SUPPRESS)  # used internally
    add_model_args(parser)
    args = parser.parse_args()
    use_model(args.model, args.gguf)

    if args.child:  # we are the child process: measure and print one JSON line
        print("RESULT " + json.dumps(measure(args.child)))
        return

    import torch
    has_cuda = torch.cuda.is_available()
    labels = [c.strip() for c in args.only.split(",")] if args.only else list(CONFIGS)
    rows = []
    raw = []  # every single run, so the spread can be analysed later
    for label in labels:
        if "cuda" in label and not has_cuda:
            print(f"skip {label}: no CUDA GPU")
            continue
        if not available(label):
            print(f"skip {label}: no GGUF file for this model")
            continue
        runs = []
        for i in range(args.runs):
            print(f"running {label} ({i + 1}/{args.runs}) ...", flush=True)
            proc = subprocess.run([sys.executable, __file__, "--child", label,
                                   "--model", MODEL, "--gguf", GGUF],
                                  check=False, capture_output=True, text=True)
            lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")]
            if proc.returncode != 0 or not lines:
                print(f"  failed (exit {proc.returncode}):", proc.stderr.strip()[-300:])
                continue
            runs.append(json.loads(lines[-1][len("RESULT "):]))
            raw.append({**runs[-1], "run": i + 1})
        if runs:
            rows.append(combine(runs))

    print(f"\n{MODEL} | {len(PROMPTS)} prompts | {N_NEW} new tokens | "
          f"median of {REPEATS} timings x {args.runs} run(s)")
    print(f"{'config':<22}{'load s':>8}{'latency ms':>12}{'tok/s':>8}"
          f"{'tok/s range':>14}{'RAM MB':>8}{'GPU MB':>8}")
    for r in rows:
        gpu = r["peak_gpu_mb"] if r["peak_gpu_mb"] is not None else "-"
        spread = f"{r['tokens_per_s_min']}-{r['tokens_per_s_max']}"
        print(f"{r['config']:<22}{r['load_s']:>8}{r['latency_ms']:>12}"
              f"{r['tokens_per_s']:>8}{spread:>14}{r['peak_ram_mb']:>8}{gpu:>8}")

    machine = {"python": platform.python_version(), "torch": torch.__version__,
               "cpu": platform.processor() or platform.machine(),
               "gpu": torch.cuda.get_device_name(0) if has_cuda else None}
    out = {"model": MODEL, "gguf": GGUF, "prompts": PROMPTS, "new_tokens": N_NEW,
           "repeats": REPEATS, "runs": args.runs, "machine": machine,
           "results": rows, "raw": raw}
    out_path = results_dir() / args.bench_file
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if args.merge and out_path.exists():
        out = merge(json.loads(out_path.read_text(encoding="utf-8")), out)
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nsaved {out_path}")


if __name__ == "__main__":
    main()
