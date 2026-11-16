from difftest.metrics.first_divergence import first_divergence


def test_first_different_token():
    tokens_a = [10, 20, 30, 40]
    tokens_b = [10, 20, 35, 40]

    assert first_divergence(tokens_a, tokens_b) == 2
def test_identical_tokens():
    tokens_a = [10, 20, 30]
    tokens_b = [10, 20, 30]

    assert first_divergence(tokens_a, tokens_b) is None    
def test_different_lengths():
    tokens_a = [10, 20]
    tokens_b = [10, 20, 30]

    assert first_divergence(tokens_a, tokens_b) == 2    
def test_both_empty():
    assert first_divergence([], []) is None


def test_one_empty():
    assert first_divergence([], [10, 20]) == 0    