"""Tests for difftest/bench.py: fair timing, memory reporting, Pareto front.

A fake runner with known costs replaces real models, so these run in the
light CI job in well under a second.
"""
import time

import numpy as np
import pytest

from difftest.bench import measure_speed, pareto_front, peak_memory, timed
from difftest.runners.base import BaseRunner, GenerationResult


class SlowRunner(BaseRunner):
    """Each generated token costs `per_token` seconds; counts every call."""

    name = "slow"

    def __init__(self, per_token=0.002, tokens=5):
        self.per_token, self.tokens, self.calls = per_token, tokens, 0

    def load(self, model_id, **options):
        pass

    def generate(self, prompts, max_new_tokens=32):
        self.calls += 1
        n = min(self.tokens, max_new_tokens)
        time.sleep(self.per_token * n * len(prompts))
        return [GenerationResult(p, "x", [1] * n) for p in prompts]

    def get_logits(self, prompt):
        return np.zeros(3, dtype=np.float32)


def test_warmup_runs_are_not_timed():
    calls = []
    times, _ = timed(lambda: calls.append(1), repeats=3, warmup=2, sync=lambda: None)
    assert len(calls) == 5 and len(times) == 3


def test_gpu_sync_is_called_around_every_timed_repeat():
    syncs = []
    timed(lambda: None, repeats=3, warmup=1, sync=lambda: syncs.append(1))
    assert len(syncs) == 6  # before and after each of the 3 timed calls


def test_timed_rejects_zero_repeats():
    with pytest.raises(ValueError):
        timed(lambda: None, repeats=0)


def test_tokens_per_second_matches_the_known_cost():
    runner = SlowRunner(per_token=0.004, tokens=5)
    result = measure_speed(runner, ["a", "b"], max_new_tokens=5, repeats=3,
                           sync=lambda: None)
    assert result["new_tokens"] == 10
    # 4 ms per token -> at most 250 tokens/s (sleep can overrun, never underrun).
    assert 150 < result["tokens_per_s"] <= 250
    assert len(result["tokens_per_s_all"]) == 3
    assert runner.calls == 4  # 1 warm-up + 3 timed


def test_measure_speed_needs_prompts():
    with pytest.raises(ValueError):
        measure_speed(SlowRunner(), [])


def test_peak_memory_reports_ram():
    mem = peak_memory()
    assert mem["peak_ram_mb"] > 1


def point(name, speed, kl):
    return {"config": name, "tokens_per_s": speed, "mean_kl": kl}


def test_pareto_front_keeps_only_undominated_setups():
    points = [point("fast_exact", 50, 0.0),
              point("slow_exact", 15, 0.0),     # dominated: slower, no more correct
              point("faster_rough", 60, 0.3),   # fastest: on the front
              point("mid_rough", 30, 0.3)]      # dominated by fast_exact
    names = [p["config"] for p in pareto_front(points)]
    assert names == ["faster_rough", "fast_exact"]  # fastest first


def test_pareto_ties_are_both_kept():
    points = [point("a", 50, 0.1), point("b", 50, 0.1)]
    assert len(pareto_front(points)) == 2  # neither is strictly better


def test_pareto_equal_speed_more_correct_wins():
    points = [point("exact", 50, 0.0), point("rough", 50, 0.2)]
    assert [p["config"] for p in pareto_front(points)] == ["exact"]


def test_pareto_tolerance_treats_noise_level_errors_as_equal():
    points = [point("slow_exact", 10, 1.6e-11),   # tiny bit "more correct"
              point("fast_exact", 30, 1.7e-11)]
    # Without tolerance, rounding noise keeps the slower setup on the front.
    assert len(pareto_front(points)) == 2
    # With the noise floor as tolerance both are equally correct: faster wins.
    front = pareto_front(points, tolerance=1.7e-11)
    assert [p["config"] for p in front] == ["fast_exact"]


def test_pareto_tolerance_keeps_real_differences():
    points = [point("exact", 10, 1e-11), point("rough", 30, 0.03)]
    assert len(pareto_front(points, tolerance=2e-11)) == 2


def test_pareto_of_nothing_is_nothing():
    assert pareto_front([]) == []


def test_bootstrap_ci_contains_the_mean_and_is_repeatable():
    from difftest.bench import bootstrap_ci
    values = [0.0, 0.1, 0.2, 0.3, 0.4, 1.0]
    low, high = bootstrap_ci(values)
    assert low < sum(values) / len(values) < high
    assert bootstrap_ci(values) == (low, high)  # fixed seed


def test_bootstrap_ci_narrows_with_more_prompts():
    from difftest.bench import bootstrap_ci
    few = bootstrap_ci([0, 1] * 5)
    many = bootstrap_ci([0, 1] * 100)
    assert many[1] - many[0] < few[1] - few[0]


def test_bootstrap_ci_of_equal_values_is_that_value():
    from difftest.bench import bootstrap_ci
    assert bootstrap_ci([0.9] * 7) == pytest.approx((0.9, 0.9))
    with pytest.raises(ValueError):
        bootstrap_ci([])
