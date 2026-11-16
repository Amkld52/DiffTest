import numpy as np
import pytest

from difftest.metrics.top_k_overlap import top_k_overlap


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