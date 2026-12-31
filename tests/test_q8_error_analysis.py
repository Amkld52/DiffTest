"""Tests for the Q8_0 simulation in scripts/q8_error_analysis.py (numpy only)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from q8_error_analysis import BLOCK, kurtosis, q8_0


def test_round_trip_error_is_at_most_half_a_step_per_block():
    w = np.random.default_rng(0).normal(size=(8, 4 * BLOCK)).astype(np.float32)
    wq, ratio = q8_0(w)
    step = np.abs(w.reshape(-1, BLOCK)).max(axis=1) / 127   # one quantisation level
    err = np.abs(w - wq).reshape(-1, BLOCK).max(axis=1)
    assert np.all(err <= step / 2 * 1.01)   # 1% slack: the scale is stored as fp16
    assert ratio.shape == (8 * 4,)


def test_exact_multiples_of_the_step_survive_and_zeros_stay_zero():
    w = np.zeros((2, BLOCK), dtype=np.float32)
    w[0, :4] = [127.0, -127.0, 64.0, 1.0]     # scale = 1, all on the grid
    wq, ratio = q8_0(w)
    assert np.array_equal(wq, w)
    assert ratio[1] == 0                      # an all-zero block has no ratio


def test_one_spike_in_a_block_costs_the_small_values_precision():
    # The "outlier" argument in one example: a block with one big value has a
    # large step, so its small values lose most of their precision.
    calm = np.full((1, BLOCK), 0.01, dtype=np.float32)
    spiky = calm.copy()
    spiky[0, 0] = 10.0
    err_calm = np.abs(calm - q8_0(calm)[0])[0, 1:].max()
    err_spiky = np.abs(spiky - q8_0(spiky)[0])[0, 1:].max()
    assert err_spiky > 100 * err_calm


def test_kurtosis():
    rng = np.random.default_rng(1)
    assert kurtosis(rng.normal(size=100_000)) == pytest.approx(0, abs=0.1)
    assert kurtosis(rng.standard_t(3, size=100_000)) > 3      # heavy tails
    assert kurtosis(np.ones(10)) == 0.0                        # no spread
