from difftest.metrics.token_match import token_match_rate
from difftest.metrics.first_divergence import first_divergence


# Tests for token match rate

def test_identical_tokens():
    assert token_match_rate([10, 20, 30], [10, 20, 30]) == 1.0


def test_partial_token_match():
    assert token_match_rate([10, 20, 30, 40], [10, 25, 30, 45]) == 0.5


def test_token_match_different_lengths():
    assert token_match_rate([10, 20, 30, 40], [10, 20]) == 0.5


def test_token_match_both_empty():
    assert token_match_rate([], []) == 1.0


def test_token_match_one_empty():
    assert token_match_rate([], [10, 20]) == 0.0


# Tests for first divergence

def test_first_different_token():
    assert first_divergence([10, 20, 30, 40], [10, 20, 35, 40]) == 2


def test_first_divergence_identical():
    assert first_divergence([10, 20, 30], [10, 20, 30]) is None


def test_first_divergence_different_lengths():
    assert first_divergence([10, 20], [10, 20, 30]) == 2


def test_first_divergence_both_empty():
    assert first_divergence([], []) is None


def test_first_divergence_one_empty():
    assert first_divergence([], [10, 20]) == 0