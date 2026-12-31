"""Tests for the recommender's decision logic and for merging benchmark runs.

They use small hand-made results, not real models, so they run in a fraction
of a second and in the light CI job.
"""
import sys
from pathlib import Path

import pytest

# The scripts are not part of the difftest package, so make them importable.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from benchmark import combine
from recommend import recommend

MODEL = "tiny/model"


def bench(speeds, runs=1, ranges=None):
    """benchmark.json-like data. speeds: {config: tokens/s};
    ranges: {config: (slowest, fastest)} for multi-run files."""
    rows = []
    for config, tps in speeds.items():
        row = {"config": config, "tokens_per_s": tps}
        if ranges:
            row["tokens_per_s_min"], row["tokens_per_s_max"] = ranges[config]
        rows.append(row)
    return {"model": MODEL, "runs": runs, "results": rows,
            "machine": {"gpu": None}}


def corr(quality, reference="ref"):
    """correctness.json-like data. quality: {config: (mean_kl, top1, token_match)}."""
    rows = [{"config": c, "mean_kl": kl, "max_kl": kl, "top1": t1, "token_match": tm}
            for c, (kl, t1, tm) in quality.items()]
    return {"model": MODEL, "reference": reference, "results": rows}


def test_picks_the_fastest_configuration_inside_the_limits():
    result = recommend(bench({"ref": 10, "fast_bad": 90, "fast_ok": 50}),
                       corr({"fast_bad": (0.5, 0.6, 0.2), "fast_ok": (0.01, 1.0, 1.0)}),
                       max_mean_kl=0.05, min_top1=0.9)
    assert [c for c, _, _ in result["passed"]] == ["fast_ok", "ref"]
    assert result["failed"][0][0] == "fast_bad"


def test_failure_reasons_name_every_broken_limit():
    result = recommend(bench({"ref": 10, "x": 20}), corr({"x": (0.5, 0.6, 0.2)}),
                       max_mean_kl=0.05, min_top1=0.9, min_token_match=0.5)
    reason = dict(result["failed"])["x"]
    assert "mean KL" in reason and "top-1" in reason and "token match" in reason


def test_token_match_limit_is_only_used_when_given():
    data = (bench({"ref": 10, "x": 20}), corr({"x": (0.0, 1.0, 0.1)}))
    assert recommend(*data, max_mean_kl=0.05, min_top1=0.9)["passed"][0][0] == "x"
    with_limit = recommend(*data, max_mean_kl=0.05, min_top1=0.9, min_token_match=0.5)
    assert with_limit["passed"][0][0] == "ref"


def test_limits_are_inclusive():
    # Exactly at the limit counts as inside it.
    result = recommend(bench({"ref": 10, "x": 20}), corr({"x": (0.05, 0.9, 1.0)}),
                       max_mean_kl=0.05, min_top1=0.9)
    assert result["passed"][0][0] == "x"


def test_configuration_without_a_speed_result_fails_with_a_reason():
    result = recommend(bench({"ref": 10}), corr({"x": (0.0, 1.0, 1.0)}),
                       max_mean_kl=0.05, min_top1=0.9)
    assert ("x", "no benchmark result") in result["failed"]


def test_nothing_passes_gives_an_empty_answer_not_a_crash():
    result = recommend(bench({"x": 20}), corr({"x": (1.0, 0.0, 0.0)}),
                       max_mean_kl=0.05, min_top1=0.9)
    assert result["passed"] == [] and result["tied"] == []


def test_results_from_different_models_are_refused():
    other = corr({"x": (0.0, 1.0, 1.0)})
    other["model"] = "another/model"
    with pytest.raises(ValueError, match="model mismatch"):
        recommend(bench({"ref": 10, "x": 20}), other, max_mean_kl=1, min_top1=0)


def test_single_run_tie_uses_five_percent():
    quality = corr({"a": (0, 1, 1), "b": (0, 1, 1), "c": (0, 1, 1)})
    result = recommend(bench({"ref": 1, "a": 100, "b": 96, "c": 90}), quality,
                       max_mean_kl=1, min_top1=0)
    assert result["tied"] == ["b"]  # 96 is within 5% of 100; 90 is not
    assert "single run" in result["tie_rule"]


def test_multi_run_tie_uses_overlapping_speed_ranges():
    quality = corr({"a": (0, 1, 1), "b": (0, 1, 1), "c": (0, 1, 1)})
    ranges = {"ref": (1, 1), "a": (80, 120), "b": (60, 85), "c": (40, 70)}
    result = recommend(bench({"ref": 1, "a": 100, "b": 70, "c": 55}, runs=3,
                             ranges=ranges),
                       quality, max_mean_kl=1, min_top1=0)
    # b's fastest run (85) beats a's slowest (80): cannot tell them apart.
    # c's fastest (70) is below a's slowest (80): a really is faster.
    assert result["tied"] == ["b"]
    assert "3 runs" in result["tie_rule"]


def test_one_run_with_ranges_still_uses_five_percent():
    # With one run, min == max, so "overlap" would almost never happen.
    quality = corr({"a": (0, 1, 1), "b": (0, 1, 1)})
    ranges = {"ref": (1, 1), "a": (100, 100), "b": (97, 97)}
    result = recommend(bench({"ref": 1, "a": 100, "b": 97}, runs=1, ranges=ranges),
                       quality, max_mean_kl=1, min_top1=0)
    assert result["tied"] == ["b"]


def test_combine_takes_medians_and_keeps_the_speed_spread():
    runs = [{"config": "x", "load_s": s, "latency_ms": 10.0, "tokens_per_s": t,
             "new_tokens": 32, "peak_ram_mb": 100, "peak_gpu_mb": None}
            for s, t in [(1.0, 50.0), (3.0, 30.0), (2.0, 40.0)]]
    row = combine(runs)
    assert row["runs"] == 3
    assert row["load_s"] == 2.0 and row["tokens_per_s"] == 40.0
    assert (row["tokens_per_s_min"], row["tokens_per_s_max"]) == (30.0, 50.0)
    assert row["peak_gpu_mb"] is None  # CPU-only configs have no GPU memory


# Cases where the right answer is known in advance. The numbers are shaped
# like the real Qwen2.5-0.5B results (NOTES.md), with made-up speeds.
REAL_SPEEDS = {"ref": 12, "hf fp16": 34, "hf int8": 6, "hf int4": 80, "llama.cpp q8": 19}
REAL_QUALITY = {"hf fp16": (3e-5, 1.0, 1.0), "hf int8": (0.014, 0.90, 0.63),
                "hf int4": (0.343, 0.71, 0.31), "llama.cpp q8": (0.033, 0.90, 0.58)}


def test_tight_limit_excludes_int4_even_though_it_is_fastest():
    result = recommend(bench(REAL_SPEEDS), corr(REAL_QUALITY),
                       max_mean_kl=0.05, min_top1=0.9)
    assert result["passed"][0][0] == "hf fp16"
    assert "hf int4" in dict(result["failed"])


def test_loose_limit_picks_the_fastest_setup():
    result = recommend(bench(REAL_SPEEDS), corr(REAL_QUALITY),
                       max_mean_kl=10, min_top1=0)
    assert result["passed"][0][0] == "hf int4"
    assert result["failed"] == []


def test_zero_tolerance_leaves_only_the_reference():
    result = recommend(bench(REAL_SPEEDS), corr(REAL_QUALITY),
                       max_mean_kl=0, min_top1=1)
    assert [c for c, _, _ in result["passed"]] == ["ref"]


def test_passed_list_is_sorted_fastest_first():
    result = recommend(bench(REAL_SPEEDS), corr(REAL_QUALITY),
                       max_mean_kl=10, min_top1=0)
    speeds = [s["tokens_per_s"] for _, s, _ in result["passed"]]
    assert speeds == sorted(speeds, reverse=True)


def test_nan_correctness_never_passes():
    # A broken engine can give NaN logits, hence NaN KL. NaN compares False
    # with everything, so a plain "> limit" check would let it through.
    nan = float("nan")
    result = recommend(bench({"ref": 10, "broken": 99}),
                       corr({"broken": (nan, nan, nan)}),
                       max_mean_kl=0.05, min_top1=0.9, min_token_match=0.5)
    assert result["passed"][0][0] == "ref"
    assert "broken" in dict(result["failed"])


def test_setup_with_speed_but_no_correctness_is_reported_not_dropped():
    # The fastest setup was never checked for correctness: it must not win,
    # and the report must say why it is missing.
    result = recommend(bench({"ref": 10, "unchecked": 99}), corr({}),
                       max_mean_kl=1, min_top1=0)
    assert result["passed"][0][0] == "ref"
    assert ("unchecked", "no correctness result") in result["failed"]


def test_failure_reason_shows_enough_digits_to_see_why():
    # 116/129 = 0.899 fails a 0.9 limit; "0.90 < 0.9" would look wrong.
    result = recommend(bench({"ref": 10, "x": 20}), corr({"x": (0.0, 116 / 129, 1.0)}),
                       max_mean_kl=1, min_top1=0.9)
    assert "top-1 0.899 < 0.9" in dict(result["failed"])["x"]


# --- Stress tests (docs/recommender_eval.md) -------------------------------

def test_mixed_single_run_and_multi_run_rows_do_not_crash():
    # Before: KeyError 'tokens_per_s_max' when the fastest setup had a speed
    # range but another passing setup had only a single-run speed.
    b = bench({"ref": 10, "x": 20, "y": 15}, runs=3)
    b["results"][0].update(tokens_per_s_min=9, tokens_per_s_max=11)
    b["results"][1].update(tokens_per_s_min=19, tokens_per_s_max=21)
    result = recommend(b, corr({"x": (0, 1, 1), "y": (0, 1, 1)}), max_mean_kl=1, min_top1=0)
    assert result["passed"][0][0] == "x" and result["tied"] == []


def test_duplicate_rows_are_refused_not_silently_overwritten():
    b = bench({"ref": 10, "x": 20})
    b["results"].append({"config": "x", "tokens_per_s": 5})
    with pytest.raises(ValueError, match="x more than once"):
        recommend(b, corr({"x": (0, 1, 1)}), max_mean_kl=1, min_top1=0)
    c = corr({"x": (0, 1, 1)})
    c["results"].append(dict(c["results"][0]))
    with pytest.raises(ValueError, match="correctness results list x"):
        recommend(bench({"ref": 10, "x": 20}), c, max_mean_kl=1, min_top1=0)


def test_nan_limit_is_refused():
    with pytest.raises(ValueError, match="NaN"):
        recommend(bench({"ref": 10}), corr({}), max_mean_kl=float("nan"), min_top1=0.9)


def test_limit_exactly_at_the_measured_value_passes_and_one_step_below_fails():
    import math
    value = 0.0298
    data = (bench({"ref": 10, "x": 20}), corr({"x": (value, 1, 1)}))
    assert recommend(*data, max_mean_kl=value, min_top1=1)["passed"][0][0] == "x"
    below = recommend(*data, max_mean_kl=math.nextafter(value, 0), min_top1=1)
    assert below["passed"][0][0] == "ref"
    # The same for top-1: 116/129 must fail a 0.9 limit and pass 116/129.
    t1 = (bench({"ref": 10, "x": 20}), corr({"x": (0, 116 / 129, 1)}))
    assert recommend(*t1, max_mean_kl=1, min_top1=0.9)["passed"][0][0] == "ref"
    assert recommend(*t1, max_mean_kl=1, min_top1=116 / 129)["passed"][0][0] == "x"


def test_extreme_limits():
    data = (bench({"ref": 10, "x": 20}), corr({"x": (5.0, 0.0, 0.0)}))
    # Infinitely loose: everything passes, the fastest wins.
    assert recommend(*data, max_mean_kl=float("inf"), min_top1=0)["passed"][0][0] == "x"
    # Impossible: nothing passes, not even the reference, and every setup says why.
    impossible = recommend(*data, max_mean_kl=-1, min_top1=1.5)
    assert impossible["passed"] == [] and len(impossible["failed"]) == 2


def test_missing_data():
    # No benchmark rows: nothing can be recommended, each setup says why.
    none = recommend(bench({}), corr({"x": (0, 1, 1)}), max_mean_kl=1, min_top1=0)
    assert none["passed"] == []
    assert dict(none["failed"]) == {"x": "no benchmark result", "ref": "no benchmark result"}
    # No correctness rows: only the reference (correct by definition) can pass.
    only_ref = recommend(bench({"ref": 10, "x": 20}), corr({}), max_mean_kl=1, min_top1=0)
    assert [c for c, _, _ in only_ref["passed"]] == ["ref"]
    assert ("x", "no correctness result") in only_ref["failed"]


def test_benchmark_merge_replaces_only_measured_setups():
    from benchmark import merge
    base = {"model": "m", "prompts": ["p"], "new_tokens": 32, "repeats": 3, "runs": 5}
    old = {**base, "results": [{"config": "a", "tokens_per_s": 1}, {"config": "b", "tokens_per_s": 2}],
           "raw": [{"config": "a", "run": 1}, {"config": "b", "run": 1}]}
    new = {**base, "results": [{"config": "b", "tokens_per_s": 9}], "raw": [{"config": "b", "run": 1}]}
    merged = merge(old, new)
    assert {r["config"]: r["tokens_per_s"] for r in merged["results"]} == {"a": 1, "b": 9}
    assert len(merged["raw"]) == 2
    with pytest.raises(SystemExit, match="runs differs"):
        merge(old, {**new, "runs": 3})


def test_overlapping_speed_ranges_mean_no_confident_pick():
    # a's slowest run (80) is below b's fastest (85): the speeds cannot say
    # which is faster, so the recommender must not name a single winner.
    quality = corr({"a": (0, 1, 1), "b": (0, 1, 1)})
    ranges = {"ref": (1, 1), "a": (80, 120), "b": (60, 85)}
    result = recommend(bench({"ref": 1, "a": 100, "b": 70}, runs=5, ranges=ranges),
                       quality, max_mean_kl=1, min_top1=0)
    assert result["confident"] is False
    assert result["passed"][0][0] == "a" and result["tied"] == ["b"]


def test_separate_speed_ranges_give_a_confident_pick():
    quality = corr({"a": (0, 1, 1), "b": (0, 1, 1)})
    ranges = {"ref": (1, 1), "a": (90, 110), "b": (60, 85)}
    result = recommend(bench({"ref": 1, "a": 100, "b": 70}, runs=5, ranges=ranges),
                       quality, max_mean_kl=1, min_top1=0)
    assert result["confident"] is True and result["tied"] == []


def test_official_qwen_files_are_left_out_unless_asked_for():
    qwen = "Qwen/Qwen2.5-0.5B-Instruct"
    speeds = {"hf fp32 cpu": 10, "llama.cpp q8 cpu": 50, "llama.cpp q8 selfconv cpu": 40}
    b = bench(speeds) | {"model": qwen}
    c = corr({"llama.cpp q8 cpu": (0, 1, 1), "llama.cpp q8 selfconv cpu": (0, 1, 1)},
             reference="hf fp32 cpu") | {"model": qwen}
    result = recommend(b, c, max_mean_kl=1, min_top1=0)
    assert result["passed"][0][0] == "llama.cpp q8 selfconv cpu"
    assert any(cfg == "llama.cpp q8 cpu" and "different weights" in why
               for cfg, why in result["failed"])
    result = recommend(b, c, max_mean_kl=1, min_top1=0, include_different_weights=True)
    assert result["passed"][0][0] == "llama.cpp q8 cpu"


def test_other_models_official_files_are_kept():
    b = bench({"ref": 1, "llama.cpp q8 cpu": 50}) | {"model": "EleutherAI/pythia-410m"}
    c = corr({"llama.cpp q8 cpu": (0, 1, 1)}) | {"model": "EleutherAI/pythia-410m"}
    assert recommend(b, c, max_mean_kl=1, min_top1=0)["passed"][0][0] == "llama.cpp q8 cpu"
