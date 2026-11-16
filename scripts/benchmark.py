"""Speed and memory of each stack / precision on the same prompts.

Each configuration runs in its own Python process, so memory numbers do not
leak from one configuration into the next. For every configuration we measure:
  load_s          - time to load the model
  latency_ms      - one forward pass over a prompt (get_logits), median
  tokens_per_s    - greedy generation speed, new tokens per second
  peak_ram_mb     - highest memory the whole process used (CPU RAM)
  peak_gpu_mb     - highest GPU memory PyTorch allocated (HF on CUDA only)
Results are printed and saved to results/benchmark.json. This only measures
speed; whether a configuration is correct enough is decided elsewhere.

Usage: python scripts/benchmark.py            (all configurations)
       python scripts/benchmark.py --only "hf fp16 cuda"
(--only also overwrites results/benchmark.json, with just that one row.)
The first ONNX run includes the one-off export, so its load time and RAM are
much higher than later runs.
"""
import argparse
import json
import platform
import resource
import statistics
import subprocess
import sys
import time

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

# label -> (stack, load options). GPU rows are skipped when there is no CUDA.
CONFIGS = {
    "hf fp32 cpu": ("hf", {"precision": "fp32", "device": "cpu"}),
    "hf fp16 cuda": ("hf", {"precision": "fp16", "device": "cuda"}),
    "hf int8 cuda": ("hf", {"precision": "int8", "device": "cuda"}),
    "hf int4 cuda": ("hf", {"precision": "int4", "device": "cuda"}),
    "llama.cpp q8 cpu": ("llamacpp", {}),
    "onnxruntime fp32 cpu": ("onnx", {}),
}


def make_runner(label):
    """An unloaded runner for a configuration, plus what to pass to load().
    Shared with correctness.py so both measure exactly the same setups."""
    stack, options = CONFIGS[label]
    if stack == "hf":
        from difftest.runners.hf import HFRunner
        return HFRunner(), MODEL, options
    if stack == "llamacpp":
        from difftest.runners.llamacpp import LlamaCppRunner
        return LlamaCppRunner(), GGUF, options
    from difftest.runners.onnxrt import OnnxRuntimeRunner
    return OnnxRuntimeRunner(), MODEL, options


def measure(label):
    """Runs inside the child process: benchmark one configuration."""
    import torch  # imported here so the parent process stays light

    runner, model_id, options = make_runner(label)
    start = time.perf_counter()
    runner.load(model_id, **options)
    load_s = time.perf_counter() - start

    def timed(fn):
        fn()  # warm-up: first calls are slower (caches, GPU kernels)
        times = []
        for _ in range(REPEATS):
            if torch.cuda.is_available():
                torch.cuda.synchronize()  # GPU work is asynchronous; wait for it
            t = time.perf_counter()
            result = fn()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            times.append(time.perf_counter() - t)
        return statistics.median(times), result

    latency, _ = timed(lambda: [runner.get_logits(p) for p in PROMPTS])
    gen_time, gens = timed(lambda: runner.generate(PROMPTS, max_new_tokens=N_NEW))
    new_tokens = sum(len(g.token_ids) for g in gens)

    on_gpu = options.get("device") == "cuda"
    return {
        "config": label,
        "load_s": round(load_s, 2),
        "latency_ms": round(1000 * latency / len(PROMPTS), 1),
        "tokens_per_s": round(new_tokens / gen_time, 1),
        "new_tokens": new_tokens,
        # ru_maxrss is in kilobytes on Linux.
        "peak_ram_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
        "peak_gpu_mb": (round(torch.cuda.max_memory_allocated() / 2**20)
                        if on_gpu else None),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", help="run just this configuration")
    parser.add_argument("--child", help=argparse.SUPPRESS)  # used internally
    args = parser.parse_args()

    if args.child:  # we are the child process: measure and print one JSON line
        print("RESULT " + json.dumps(measure(args.child)))
        return

    import torch
    has_cuda = torch.cuda.is_available()
    labels = [args.only] if args.only else list(CONFIGS)
    rows = []
    for label in labels:
        if "cuda" in label and not has_cuda:
            print(f"skip {label}: no CUDA GPU")
            continue
        print(f"running {label} ...", flush=True)
        proc = subprocess.run([sys.executable, __file__, "--child", label],
                              check=False, capture_output=True, text=True)
        lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")]
        if proc.returncode != 0 or not lines:
            print(f"  failed (exit {proc.returncode}):", proc.stderr.strip()[-300:])
            continue
        rows.append(json.loads(lines[-1][len("RESULT "):]))

    print(f"\n{MODEL} | {len(PROMPTS)} prompts | {N_NEW} new tokens | "
          f"median of {REPEATS}")
    print(f"{'config':<22}{'load s':>8}{'latency ms':>12}{'tok/s':>8}"
          f"{'RAM MB':>8}{'GPU MB':>8}")
    for r in rows:
        gpu = r["peak_gpu_mb"] if r["peak_gpu_mb"] is not None else "-"
        print(f"{r['config']:<22}{r['load_s']:>8}{r['latency_ms']:>12}"
              f"{r['tokens_per_s']:>8}{r['peak_ram_mb']:>8}{gpu:>8}")

    machine = {"python": platform.python_version(), "torch": torch.__version__,
               "cpu": platform.processor() or platform.machine(),
               "gpu": torch.cuda.get_device_name(0) if has_cuda else None}
    out = {"model": MODEL, "gguf": GGUF, "prompts": PROMPTS, "new_tokens": N_NEW,
           "repeats": REPEATS, "machine": machine, "results": rows}
    import os
    os.makedirs("results", exist_ok=True)
    with open("results/benchmark.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print("\nsaved results/benchmark.json")


if __name__ == "__main__":
    main()
