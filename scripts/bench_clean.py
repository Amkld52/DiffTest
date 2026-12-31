"""Speed benchmark of every CPU setup, in randomised order, with the machine's state logged.

Each run is one fresh process measuring one setup of one model, with exactly
the same code and settings as benchmark.py (its --child mode: one warm-up,
then the median of REPEATS timings of the same prompts). The runs of all
setups and models are shuffled (fixed seed), so a slow phase of the machine
does not fall on one setup only.

Before and after every run the machine's state is recorded:
  - CPU busy share over one second (all cores, from /proc/stat), load average
  - available memory
  - the five processes using the most CPU right now (%CPU of one core)
  - CPU clock (from /proc/cpuinfo) and temperature, where the machine reports
    them (under WSL there is no temperature and the clock is a fixed value)
Before each run it waits (up to WAIT_MAX_S) until the CPU is quiet
(busy share below QUIET_PCT), and records how long it waited.

Writes results/<model>/benchmark-clean.json in benchmark.py's format (so
pareto.py, recommend.py and recommend_eval.py read it with
--bench-file benchmark-clean.json) and appends every run, with its state, to
results/bench-clean-log.jsonl as it goes. Setups: every CPU setup of a model
that has a correctness result on the extended prompt set (plus the HF fp32
reference), and whose file is on disk.

Usage: python scripts/bench_clean.py [--runs 5] [--seed 0]
"""
import argparse
import json
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

import benchmark as b

MODELS = {"Qwen/Qwen2.5-0.5B-Instruct": "models/qwen2.5-0.5b-instruct-q8_0.gguf",
          "HuggingFaceTB/SmolLM2-360M-Instruct": "models/smollm2-360m-instruct-q8_0.gguf",
          "ibm-granite/granite-4.0-350m": "models/granite-4.0-350m-Q8_0.gguf",
          "EleutherAI/pythia-410m": "models/pythia-410m.Q8_0.gguf",
          "openai-community/gpt2-medium": "models/gpt2-medium.Q8_0.gguf"}
LOG = Path("results/bench-clean-log.jsonl")
BENCH_FILE = "benchmark-clean.json"
QUIET_PCT = 10.0     # CPU busy share (%) counted as quiet before a run
WAIT_MAX_S = 120     # longest wait for a quiet CPU before running anyway
RUN_TIMEOUT_S = 900  # one run may take at most 15 minutes


def cpu_busy_pct(seconds=1.0):
    """Share of CPU time not idle over `seconds`, all cores (from /proc/stat)."""
    def read():
        fields = [int(x) for x in Path("/proc/stat").read_text().split("\n")[0].split()[1:]]
        idle = fields[3] + fields[4]  # idle + iowait
        return sum(fields), idle
    total1, idle1 = read()
    time.sleep(seconds)
    total2, idle2 = read()
    return round(100.0 * (1 - (idle2 - idle1) / max(total2 - total1, 1)), 1)


def machine_state():
    """What else the machine is doing right now (see the module docstring)."""
    mem = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    mhz = [float(line.split(":")[1]) for line in Path("/proc/cpuinfo").read_text().splitlines()
           if line.startswith("cpu MHz")]
    temps = [int(p.read_text()) / 1000 for p in Path("/sys/class/thermal").glob("thermal_zone*/temp")]
    # Two top samples half a second apart; the second shows current CPU use
    # (ps would show each process's average since it started).
    screen = subprocess.run(["top", "-b", "-n", "2", "-d", "0.5", "-w", "200", "-o", "%CPU"],
                            capture_output=True, text=True, check=False).stdout
    last = screen.split("\ntop - ")[-1].splitlines()
    head = next(i for i, line in enumerate(last) if line.split()[:1] == ["PID"])
    top = [f"{p[8]} {p[11]}" for p in (line.split() for line in last[head + 1:])
           if len(p) >= 12 and p[11] != "top"]
    return {"time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "cpu_busy_pct": cpu_busy_pct(),
            "loadavg_1m": float(Path("/proc/loadavg").read_text().split()[0]),
            "mem_available_mb": int(mem["MemAvailable"].split()[0]) // 1024,
            "cpu_mhz_mean": round(sum(mhz) / len(mhz), 1) if mhz else None,
            "temperature_c": max(temps) if temps else None,
            "top_processes": [line.strip() for line in top[:5]]}


def wait_for_quiet():
    """Wait until the CPU is quiet (or WAIT_MAX_S passed); seconds waited."""
    start = time.monotonic()
    while time.monotonic() - start < WAIT_MAX_S and cpu_busy_pct() >= QUIET_PCT:
        pass
    return round(time.monotonic() - start, 1)


def setups_for(model):
    """CPU setups of a model with a correctness result and a file on disk."""
    b.use_model(model, MODELS[model])
    corr = json.loads((b.results_dir() / "correctness-extended.json").read_text(encoding="utf-8"))
    scored = {r["config"] for r in corr["results"]} | {"hf fp32 cpu"}
    return [label for label in b.CONFIGS
            if "cuda" not in label and label in scored and b.available(label)]


def run_one(model, label):
    """One fresh process measuring one setup, as benchmark.py does."""
    proc = subprocess.run([sys.executable, "scripts/benchmark.py", "--child", label,
                           "--model", model, "--gguf", MODELS[model]],
                          capture_output=True, text=True, check=False, timeout=RUN_TIMEOUT_S)
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")]
    if proc.returncode != 0 or not lines:
        raise SystemExit(f"{model} {label} failed (exit {proc.returncode}): {proc.stderr.strip()[-500:]}")
    return json.loads(lines[-1][len("RESULT "):])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    jobs = [(model, label, i + 1) for model in MODELS for label in setups_for(model)
            for i in range(args.runs)]
    random.Random(args.seed).shuffle(jobs)
    print(f"{len(jobs)} runs in random order (seed {args.seed})", flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    raw = {model: [] for model in MODELS}
    for order, (model, label, run) in enumerate(jobs, 1):
        waited = wait_for_quiet()
        before = machine_state()
        result = run_one(model, label)
        after = machine_state()
        row = {**result, "run": run, "order": order, "waited_s": waited,
               "before": before, "after": after}
        raw[model].append(row)
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps({"model": model, **row}, ensure_ascii=False) + "\n")
        print(f"{order}/{len(jobs)} {model} | {label} | {result['tokens_per_s']} tok/s | "
              f"busy before {before['cpu_busy_pct']}% after {after['cpu_busy_pct']}%", flush=True)
    import torch
    machine = {"python": platform.python_version(), "torch": torch.__version__,
               "cpu": platform.processor() or platform.machine(), "gpu": None}
    for model, rows in raw.items():
        b.use_model(model, MODELS[model])
        by_setup = {}
        for r in rows:
            by_setup.setdefault(r["config"], []).append(r)
        out = {"model": model, "gguf": MODELS[model], "prompts": b.PROMPTS,
               "new_tokens": b.N_NEW, "repeats": b.REPEATS, "runs": args.runs,
               "order": "randomised", "seed": args.seed, "machine": machine,
               "results": [b.combine(runs) for runs in by_setup.values()], "raw": rows}
        path = b.results_dir() / BENCH_FILE
        path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"saved {path}")


if __name__ == "__main__":
    main()
