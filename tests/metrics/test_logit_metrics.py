import numpy as np
import pytest

from difftest.metrics.top_k_overlap import top_k_overlap
from difftest.metrics.kl_divergence import _checked_kl, kl_divergence


@pytest.mark.parametrize("side", [0, 1])
@pytest.mark.parametrize("mask", [[False, True], False])
def test_logit_metrics_reject_masked_arrays(side, mask):
    pair = [np.array([1.0, 0.0]), np.array([1.0, 0.0])]
    pair[side] = np.ma.array([1.0, 2.0], mask=mask)
    with pytest.raises(ValueError, match="masked"):
        top_k_overlap(*pair, k=1)
    with pytest.raises(ValueError, match="masked"):
        kl_divergence(*pair)


def test_top_k_exceeds_vocabulary():
    logits = np.array([1.0, 0.0])
    with pytest.raises(ValueError, match="cannot exceed the vocabulary size"):
        top_k_overlap(logits, logits, k=3)


# Check when the models share one of their top two tokens
def test_partial_overlap():
    logits_a = np.array([0.1, 0.9, 0.8, 0.2])
    logits_b = np.array([0.9, 0.8, 0.1, 0.2])

    assert top_k_overlap(logits_a, logits_b, k=2) == 0.5


# Check when both models have the same top tokens
def test_full_overlap():
    logits_a = np.array([0.1, 0.9, 0.8, 0.2])
    logits_b = np.array([0.2, 0.8, 0.9, 0.1])

    assert top_k_overlap(logits_a, logits_b, k=2) == 1.0


# Check when the top tokens are completely different
def test_no_overlap():
    logits_a = np.array([0.9, 0.8, 0.2, 0.1])
    logits_b = np.array([0.1, 0.2, 0.8, 0.9])

    assert top_k_overlap(logits_a, logits_b, k=2) == 0.0


@pytest.mark.parametrize("b", [[2.0, 1.0, 0.0], [1.0, 2.0, 0.0]])
def test_top_one_matches_argmax_with_tied_maximum(b):
    a = np.array([1.0, 1.0, 0.0])
    b = np.array(b)
    expected = float(np.argmax(a) == np.argmax(b))
    assert top_k_overlap(a, b, k=1) == expected


@pytest.mark.parametrize("dtype", [np.float16, np.float64])
def test_top_k_boundary_tie_prefers_lower_token_id(dtype):
    # Token 3 wins outright. Token 1 beats token 2 for the remaining slot.
    a = np.array([0, 4, 4, 5], dtype=dtype)
    b = np.array([0, 4, 1, 5], dtype=dtype)
    assert top_k_overlap(a, b, k=2) == 1.0


def test_top_k_all_equal_selects_lowest_ids():
    assert top_k_overlap(np.ones(4), np.array([4, 3, 2, 1]), k=2) == 1.0


def test_top_k_full_vocabulary():
    a = np.array([1.0, 3.0, 2.0])
    assert top_k_overlap(a, -a, k=a.size) == 1.0


def test_top_k_symmetric_with_ties():
    a = np.array([3, 3, 1, 0])
    b = np.array([1, 2, 3, 2])
    assert top_k_overlap(a, b, k=2) == top_k_overlap(b, a, k=2) == 0.5


# Check that an invalid k is rejected
@pytest.mark.parametrize("k", [0, -1, 1.5, True])
def test_invalid_k(k):
    logits = np.array([0.1, 0.9, 0.8])

    with pytest.raises(ValueError):
        top_k_overlap(logits, logits, k=k)


# Check that different vocabulary sizes are rejected
def test_different_vocab_sizes():
    logits_a = np.array([0.1, 0.9, 0.8])
    logits_b = np.array([0.1, 0.9])

    with pytest.raises(ValueError):
        top_k_overlap(logits_a, logits_b, k=2)


# Check that NaN values are rejected
def test_invalid_logits():
    logits_a = np.array([0.1, np.nan, 0.8])
    logits_b = np.array([0.1, 0.9, 0.8])

    with pytest.raises(ValueError):
        top_k_overlap(logits_a, logits_b, k=2)

def test_kl_divergence_identical():
    # Two identical model outputs should have zero divergence
    logits_a = np.array([2.0, 1.0, 0.0])
    logits_b = np.array([2.0, 1.0, 0.0])

    result = kl_divergence(logits_a, logits_b)

    assert result == pytest.approx(0.0, abs=1e-12)        

def test_kl_divergence_different():
    # Different model predictions should produce positive divergence
    logits_a = np.array([2.0, 1.0, 0.0])
    logits_b = np.array([0.0, 1.0, 2.0])

    result = kl_divergence(logits_a, logits_b)

    assert result > 0.0  

@pytest.mark.parametrize(
    "logits_a, logits_b",
    [
        # Different vocabulary sizes
        (np.array([1.0, 2.0]), np.array([1.0])),

        # Empty arrays
        (np.array([]), np.array([])),

        # Two-dimensional arrays
        (np.array([[1.0, 2.0]]), np.array([[1.0, 2.0]])),

        # NaN values
        (np.array([1.0, np.nan]), np.array([1.0, 2.0])),

        # Infinity values
        (np.array([1.0, np.inf]), np.array([1.0, 2.0])),
    ],
)
def test_kl_divergence_invalid_inputs(logits_a, logits_b):
    # Invalid model outputs should raise an error
    with pytest.raises(ValueError):
        kl_divergence(logits_a, logits_b)  

def test_kl_divergence_known_value():
    # Compare our calculation with a known KL divergence value
    logits_a = np.log(np.array([0.75, 0.25]))
    logits_b = np.log(np.array([0.50, 0.50]))

    result = kl_divergence(logits_a, logits_b)

    expected = 0.75 * np.log(0.75 / 0.50)
    expected += 0.25 * np.log(0.25 / 0.50)

    assert result == pytest.approx(expected, abs=1e-12)


def test_kl_extreme_finite_logits_raise_instead_of_returning_zero():
    logits = np.array([1e308, -1e308])
    with pytest.raises(ValueError, match="Non-finite intermediate"):
        kl_divergence(logits, -logits)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_kl_rejects_non_finite_result(value):
    with pytest.raises(ValueError, match="non-finite"):
        _checked_kl(value)


def test_kl_clamps_only_negative_roundoff():
    assert _checked_kl(-1e-16) == 0.0
    assert _checked_kl(1e-16) == 1e-16


@pytest.mark.parametrize("value", [-1e-9, -0.5])
def test_kl_rejects_negative_result_outside_tolerance(value):
    with pytest.raises(ValueError, match="Negative KL"):
        _checked_kl(value)


def test_kl_is_directional():
    a = np.log([0.9, 0.1])
    b = np.log([0.5, 0.5])
    assert kl_divergence(a, b) == pytest.approx(0.3680642071684971)
    assert kl_divergence(b, a) == pytest.approx(0.5108256237659907)


def test_kl_identical_peaked_distributions():
    logits = np.array([1000, 0, -1000], dtype=np.float32)
    assert kl_divergence(logits, logits.copy()) == 0.0


def test_kl_large_ordinary_logits():
    # A puts effectively all mass on the token B scores 2000 nats lower.
    a = np.array([1000.0, -1000.0])
    assert kl_divergence(a, -a) == pytest.approx(2000.0)


def test_kl_invariant_to_independent_logit_shifts():
    a = np.array([2.0, 1.0, -3.0])
    b = np.array([-1.0, 4.0, 0.0])
    expected = kl_divergence(a, b)
    assert kl_divergence(a + 10000, b - 5000) == pytest.approx(expected, abs=1e-12)
