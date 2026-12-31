"""Tests for scripts/correctness.py and sample_compare.py on hand-made runs."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from correctness import compare, kl
from sample_compare import subset

from difftest.collect import Record, Run


def make_run(tmp_path, name, rows):
    """rows: [(category, logits, token_ids)] -> a Run, logits saved to disk."""
    folder = tmp_path / name
    folder.mkdir()
    records = []
    for i, (cat, logits, ids) in enumerate(rows):
        path = folder / f"p{i:03d}_logits.npy"
        np.save(path, np.asarray(logits, dtype=np.float32))
        records.append(Record(f"p{i:03d}", cat, f"prompt {i}", "", ids, path, None))
    return Run({"meta": {"max_new_tokens": 2}}, records)


@pytest.fixture
def runs(tmp_path):
    ref = make_run(tmp_path, "ref", [("a", [3, 0, 0], [1, 2]), ("a", [0, 3, 0], [1, 2]),
                                     ("b", [0, 0, 3], [5, 6])])
    # Prompt 3 (category b) has a different top token and different tokens.
    other = make_run(tmp_path, "other", [("a", [3, 0, 0], [1, 2]),
                                         ("a", [0, 3, 0], [1, 2]),
                                         ("b", [3, 0, 0], [5, 7])])
    return ref, other


def test_per_category_splits_the_prompts(runs):
    result = compare(*runs)
    a, b = result["per_category"]["a"], result["per_category"]["b"]
    assert (a["prompts"], b["prompts"]) == (2, 1)
    assert a["mean_kl"] == pytest.approx(0) and a["top1"] == 1.0
    assert b["mean_kl"] > 0 and b["top1"] == 0.0 and b["token_match"] == 0.5
    assert result["top1"] == pytest.approx(2 / 3)


def test_every_mean_has_an_interval_around_it(runs):
    result = compare(*runs)
    for key in ["mean_kl", "top1", "token_match"]:
        low, high = result[f"{key}_ci"]
        assert low <= result[key] <= high


def test_subset_keeps_only_the_chosen_prompts(runs):
    ref, other = runs
    result = compare(subset(ref, {0, 1}), subset(other, {0, 1}))
    assert result["top1"] == 1.0 and list(result["per_category"]) == ["a"]


def test_noise_stats_per_prompt_and_summary(runs):
    from noise_stats import per_prompt, summarise
    ref, other = runs
    values = per_prompt(ref, ref)  # a run against itself: no noise at all
    assert values[("logits", "kl")] == pytest.approx([0, 0, 0], abs=1e-12)
    assert values[("logits", "top1_diff")] == [0, 0, 0]
    diff = per_prompt(ref, other)[("logits", "top1_diff")]
    assert diff == [0, 0, 1]
    s = summarise(diff)
    assert s["prompts"] == 3 and s["mean"] == pytest.approx(1 / 3) and s["max"] == 1
    assert s["p95"] <= s["p99"] <= s["max"]


def nearly_identical_logits():
    """Two logit vectors one float32 step apart in three places. Their true KL
    is about 1e-18, but float64 rounding makes the plain formula give
    -1.25e-16 (seed 0 was found by search, so this is a fixed example)."""
    rng = np.random.default_rng(0)
    a = rng.normal(size=512).astype(np.float32)
    b = a.copy()
    i = rng.integers(0, 512, size=3)
    b[i] = np.nextafter(b[i], np.float32(np.inf))
    return a, b


def test_kl_rounding_below_zero_is_clamped_to_zero():
    # KL can never be negative. A value within rounding error of 0 means "no
    # difference" and must not rank a setup as more correct than the reference.
    a, b = nearly_identical_logits()
    assert kl(a, b) == 0.0
    assert kl(a, a) == 0.0


def test_kl_far_below_zero_is_an_error():
    from correctness import check_kl
    assert check_kl(-5e-10) == 0.0          # within rounding error: clamped
    assert check_kl(0.25) == 0.25           # normal values pass through
    with pytest.raises(ValueError, match="negative KL"):
        check_kl(-1e-9)                     # too negative for rounding
    with pytest.raises(ValueError, match="negative KL"):
        check_kl(-0.3)
