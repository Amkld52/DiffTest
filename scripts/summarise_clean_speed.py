"""Summarise the clean speed benchmark (bench_clean.py) and compare with earlier runs.

Reads results/<model>/benchmark-clean.json and writes docs/figures/speed_clean.json:
  - per setup: runs, mean and standard deviation of tokens/s, median,
    interquartile range, slowest and fastest run, peak RAM;
  - the change from the earlier benchmarks of the same setup:
    benchmark-runs5.json (5 runs, earlier session) and benchmark.json (3 runs,
    first session), each as its median tokens/s and the clean median minus it;
  - the machine's state over all runs (largest CPU busy share and load
    average before or after a run, smallest available memory, longest wait
    for a quiet CPU, CPU clock values seen, temperature if reported, and how
    often another process used more than 5% of a core).
Committed, so the doc tables can be rebuilt from a fresh clone.

Usage: python scripts/summarise_clean_speed.py
"""
import json
from collections import Counter
from pathlib import Path

import benchmark as b
import numpy as np
from summarise_speed import MODELS

NAME = "speed_clean.json"  # written to docs/figures/ unless another folder is given
EARLIER = {"runs5": "benchmark-runs5.json", "first": "benchmark.json"}


def spread(values):
    q1, q3 = np.percentile(values, [25, 75])
    return {"runs": len(values), "mean": float(np.mean(values)),
            "sd": float(np.std(values, ddof=1)) if len(values) > 1 else None,
            "median": float(np.median(values)), "iqr": [float(q1), float(q3)],
            "min": float(min(values)), "max": float(max(values))}


def earlier_medians(folder):
    """{earlier name: {setup: median tokens/s}} from the older benchmark files."""
    out = {}
    for name, file in EARLIER.items():
        path = folder / file
        if path.exists():
            bench = json.loads(path.read_text(encoding="utf-8"))
            out[name] = {r["config"]: r["tokens_per_s"] for r in bench["results"]}
    return out


def machine_summary(rows):
    states = [r[k] for r in rows for k in ("before", "after")]
    busy = Counter()
    for s in states:
        for line in s["top_processes"]:
            pct, name = line.split(" ", 1)
            if float(pct) >= 5:  # only processes that used a visible share of a core
                busy[name] += 1
    return {"states": len(states),
            "cpu_busy_pct_max": max(s["cpu_busy_pct"] for s in states),
            "cpu_busy_pct_max_before": max(r["before"]["cpu_busy_pct"] for r in rows),
            "loadavg_1m_max_before": max(r["before"]["loadavg_1m"] for r in rows),
            "mem_available_mb_min": min(s["mem_available_mb"] for s in states),
            "waited_s_max": max(r["waited_s"] for r in rows),
            "cpu_mhz_values": sorted({s["cpu_mhz_mean"] for s in states if s["cpu_mhz_mean"]}),
            "temperature_reported": any(s["temperature_c"] is not None for s in states),
            # All of these were the code editor's own processes (names are
            # in the raw log); the summary keeps only how often one was seen.
            "busy_process_sightings": sum(busy.values())}


def main(out_dir=Path("docs/figures")):
    out = {}
    for model in MODELS:
        b.use_model(model, "")
        path = b.results_dir() / "benchmark-clean.json"
        if not path.exists():
            print(f"skip {model}: no {path}")
            continue
        bench = json.loads(path.read_text(encoding="utf-8"))
        before = earlier_medians(b.results_dir())
        setups = {}
        for row in bench["results"]:
            label = row["config"]
            s = spread([r["tokens_per_s"] for r in bench["raw"] if r["config"] == label])
            s["peak_ram_mb"] = row["peak_ram_mb"]
            s["earlier"] = {name: {"median": med[label], "change": s["median"] - med[label]}
                            for name, med in before.items() if label in med}
            setups[label] = s
        out[model] = {"source": str(path), "order": bench["order"], "seed": bench["seed"],
                      "machine": bench["machine"], "state": machine_summary(bench["raw"]),
                      "setups": setups}
        print(model, {k: round(v["median"], 1) for k, v in setups.items()})
    (out_dir / NAME).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"saved {out_dir / NAME}")


if __name__ == "__main__":
    main()
