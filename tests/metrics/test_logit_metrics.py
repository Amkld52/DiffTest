import numpy as np
import pytest

from difftest.metrics.top_k_overlap import top_k_overlap
from difftest.metrics.kl_divergence import kl_divergence 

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