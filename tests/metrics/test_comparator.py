import numpy as np
import pytest

from difftest.metrics.comparator import compare_outputs


def test_compare_identical_outputs():
    tokens = [10, 20, 30]
    logits = np.array([1.0, 2.0, 3.0])

    result = compare_outputs(tokens, tokens, logits, logits, k=2)

    assert result["token_match_rate"] == 1.0
    assert result["first_divergence"] is None
    assert result["top_k_overlap"] == 1.0
    assert result["kl_divergence"] == pytest.approx(0.0)


def test_compare_different_outputs():
    tokens_a = [10, 20, 30]
    tokens_b = [10, 25, 30]

    logits_a = np.array([5.0, 4.0, 1.0])
    logits_b = np.array([1.0, 4.0, 5.0])

    result = compare_outputs(
        tokens_a, tokens_b, logits_a, logits_b, k=2
    )

    assert result["token_match_rate"] == pytest.approx(2 / 3)
    assert result["first_divergence"] == 1
    assert result["top_k_overlap"] == 0.5
    assert result["kl_divergence"] > 0


def test_compare_rejects_invalid_logits():
    with pytest.raises(ValueError):
        compare_outputs(
            [1, 2],
            [1, 2],
            np.array([1.0, 2.0]),
            np.array([1.0, 2.0, 3.0]),
            k=2,
        )