"""Speed measurement and speed-versus-correctness trade-offs.

measure_speed()  times one loaded runner on a prompt set, fairly: warm-up
                 first, several repeats, GPU work waited for before the clock
                 stops, and the median reported with the spread.
peak_memory()    highest RAM (whole process) and GPU memory (PyTorch) so far.
pareto_front()   the setups where nothing else is both faster and at least as
                 correct: the best trade-offs.
bootstrap_ci()   a 95% confidence interval for a mean over prompts, so a
                 result on a small prompt sample comes with its uncertainty.

Memory note: peak RAM is for the whole process since it started, so measure
one configuration per process (scripts/benchmark.py does this).
"""
from __future__ import annotations

import resource
import statistics
import sys
import time
from collections.abc import Callable

import numpy as np

from difftest.runners.base import BaseRunner


def _gpu_sync() -> Callable[[], None]:
    """A function that waits for queued GPU work, or does nothing without CUDA.
    GPU calls return before the GPU finishes, so timing without this would
    measure only how fast work was queued."""
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.synchronize
    except ImportError:
        pass
    return lambda: None


def timed(fn: Callable[[], object], repeats: int = 3, warmup: int = 1,
          sync: Callable[[], None] | None = None) -> tuple[list[float], object]:
    """Run fn warmup times untimed, then `repeats` timed times.
    Returns (seconds per repeat, result of the last call)."""
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    sync = sync or _gpu_sync()
    result = None
    for _ in range(warmup):  # first calls pay for caches, kernel loading, etc.
        result = fn()
    times = []
    for _ in range(repeats):
        sync()
        start = time.perf_counter()
        result = fn()
        sync()
        times.append(time.perf_counter() - start)
    return times, result


def measure_speed(runner: BaseRunner, prompts: list[str], max_new_tokens: int = 32,
                  repeats: int = 3, warmup: int = 1,
                  sync: Callable[[], None] | None = None) -> dict:
    """Latency of one forward pass and greedy generation speed, measured the
    same way for every runner.

    latency_ms     median time of get_logits per prompt
    tokens_per_s   median over repeats of (new tokens / generation time)
    tokens_per_s_all  every repeat, so the spread is visible
    """
    if not prompts:
        raise ValueError("need at least one prompt")
    lat_times, _ = timed(lambda: [runner.get_logits(p) for p in prompts],
                         repeats, warmup, sync)
    gen_times, gens = timed(lambda: runner.generate(prompts, max_new_tokens=max_new_tokens),
                            repeats, warmup, sync)
    new_tokens = sum(len(g.token_ids) for g in gens)
    speeds = [new_tokens / t for t in gen_times]
    return {"latency_ms": 1000 * statistics.median(lat_times) / len(prompts),
            "tokens_per_s": statistics.median(speeds),
            "tokens_per_s_all": speeds,
            "new_tokens": new_tokens}


def peak_memory() -> dict:
    """Peak memory so far: RAM of this whole process, and GPU memory that
    PyTorch allocated (None when there is no CUDA GPU)."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports kilobytes, macOS bytes.
    ram_mb = rss / 2**20 if sys.platform == "darwin" else rss / 1024
    gpu_mb = None
    try:
        import torch
        if torch.cuda.is_available():
            gpu_mb = torch.cuda.max_memory_allocated() / 2**20
    except ImportError:
        pass
    return {"peak_ram_mb": ram_mb, "peak_gpu_mb": gpu_mb}


def pareto_front(points: list[dict], speed: str = "tokens_per_s",
                 error: str = "mean_kl", tolerance: float = 0.0) -> list[dict]:
    """The best trade-offs: points that no other point dominates.

    A dominates B when A is at least as fast AND at least as correct (error
    no higher), and strictly better in one of the two. The front is returned
    fastest first. Speeds are compared as given (use medians over runs).

    tolerance: errors at or below it count as 0. Pass the noise floor, so
    that rounding-level differences (say 1.6e-11 against 1.7e-11) do not
    decide which of two equally correct setups is "better".
    """
    def err(p):
        return 0.0 if p[error] <= tolerance else p[error]

    def dominates(a, b):
        return (a[speed] >= b[speed] and err(a) <= err(b)
                and (a[speed] > b[speed] or err(a) < err(b)))

    front = [p for p in points if not any(dominates(q, p) for q in points)]
    return sorted(front, key=lambda p: p[speed], reverse=True)


def bootstrap_ci(values, level: float = 0.95, resamples: int = 10_000,
                 seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for the mean of `values`.

    In plain words: pretend the prompts we have are the whole population,
    draw `resamples` new prompt sets of the same size from them (with
    replacement), and take the mean of each. The middle `level` share of
    those means is the interval. A fixed seed makes the answer repeatable.
    With one value (or all values equal) the interval is just that value.
    """
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0:
        raise ValueError("need at least one value")
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, v.size, size=(resamples, v.size))
    means = v[picks].mean(axis=1)
    tail = (1 - level) / 2
    low, high = np.quantile(means, [tail, 1 - tail])
    return float(low), float(high)
