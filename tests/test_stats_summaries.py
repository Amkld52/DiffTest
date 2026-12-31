"""Tests for the Phase-5 summaries: speed spread over runs and interval widths."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import summarise_speed


def test_speed_summary_gives_median_spread_and_run_count():
    # Five runs of one setup; another setup's runs must not be mixed in.
    bench = {"results": [{"config": "a", "peak_ram_mb": 100, "latency_ms": 5.0}],
             "raw": [{"config": "a", "tokens_per_s": v} for v in [10, 12, 11, 30, 9]]
                    + [{"config": "b", "tokens_per_s": 1000}]}
    row = summarise_speed.summarise(bench)["a"]
    assert row["runs"] == 5
    assert row["median"] == 11
    assert (row["min"], row["max"]) == (9, 30)
    assert row["iqr"] == [10, 12]
    assert row["peak_ram_mb"] == 100


def test_interval_half_width_and_zero_check():
    detectable = pytest.importorskip("detectable")  # needs the runner imports
    clear = detectable.interval(np.full(50, 0.5) + np.linspace(-0.01, 0.01, 50))
    assert clear["ci"][0] > 0 and abs(clear["mean"] - 0.5) < 1e-12
    assert clear["half_width"] == (clear["ci"][1] - clear["ci"][0]) / 2
    noisy = detectable.interval(np.array([-1.0, 1.0] * 25))
    assert noisy["ci"][0] < 0 < noisy["ci"][1]


def test_clean_speed_spread_and_machine_summary():
    import summarise_clean_speed as c
    s = c.spread([10.0, 12.0, 11.0, 30.0, 9.0])
    assert s["runs"] == 5 and s["median"] == 11 and s["mean"] == 14.4
    assert s["sd"] == pytest.approx(np.std([10, 12, 11, 30, 9], ddof=1))
    state = {"cpu_busy_pct": 1.0, "loadavg_1m": 2.0, "mem_available_mb": 5000,
             "cpu_mhz_mean": 2800.0, "temperature_c": None,
             "top_processes": ["50.0 editor", "1.0 other"]}
    rows = [{"waited_s": 3.0, "before": state, "after": dict(state, cpu_busy_pct=4.0)}]
    m = c.machine_summary(rows)
    assert m["cpu_busy_pct_max_before"] == 1.0 and m["cpu_busy_pct_max"] == 4.0
    assert m["busy_process_sightings"] == 2       # "editor" above 5%, before and after
    assert m["temperature_reported"] is False and m["waited_s_max"] == 3.0
