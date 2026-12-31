"""Tests for the statistics helpers in scripts/deep_analysis.py (no models)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from deep_analysis import auc, auc_ci, first_divergence, paired_diff, softmax, spearman


def test_first_divergence_finds_the_first_different_token():
    assert first_divergence([1, 2, 3], [1, 9, 3]) == 1
    assert first_divergence([1, 2, 3], [7, 2, 3]) == 0


def test_identical_outputs_never_diverge():
    assert first_divergence([1, 2, 3], [1, 2, 3]) is None
    assert first_divergence([], []) is None


def test_one_output_stopping_early_counts_as_diverging_there():
    # Same tokens, but one run stopped (stop token) after two of them.
    assert first_divergence([1, 2, 3], [1, 2]) == 2


def test_auc_perfect_none_and_ties():
    assert auc([5, 6], [1, 2]) == 1.0      # every positive above every negative
    assert auc([1, 2], [5, 6]) == 0.0
    assert auc([3], [3]) == 0.5            # a tie counts half
    assert auc([], [1]) is None            # nothing to compare


def test_spearman_is_rank_based():
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert spearman([1, 2, 3, 4], [1, 4, 9, 16]) == pytest.approx(1.0)  # monotonic
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)


def test_spearman_handles_ties_with_average_ranks():
    # Ties get the same (average) rank, so a constant-shifted copy is exact.
    assert spearman([1, 1, 2, 3], [5, 5, 6, 7]) == pytest.approx(1.0)


def test_paired_diff_mean_ratio_and_interval():
    a, c = [0.2, 0.4, 0.6], [0.1, 0.2, 0.3]
    d = paired_diff(a, c)
    assert d["mean_diff"] == pytest.approx(0.2)
    assert d["ratio_of_means"] == pytest.approx(2.0)
    assert d["ci"][0] <= d["mean_diff"] <= d["ci"][1]


def test_softmax_sums_to_one_and_keeps_order():
    p = softmax(np.array([1.0, 3.0, 2.0], dtype=np.float32))
    assert p.sum() == pytest.approx(1.0)
    assert np.argmax(p) == 1


def test_auc_interval_needs_two_changed_prompts_and_holds_the_estimate():
    score = [0.9, 0.8, 0.3, 0.2, 0.1, 0.4]
    changed = [True, True, False, False, False, False]
    lo, hi = auc_ci(score, changed)
    assert lo <= auc([0.9, 0.8], [0.3, 0.2, 0.1, 0.4]) <= hi == 1.0
    assert auc_ci(score, [True] + [False] * 5) is None  # one changed prompt: no interval
