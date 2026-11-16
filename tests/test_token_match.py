from difftest.metrics.token_match import token_match_rate


def test_matching_tokens():
    # Check that identical token lists give a perfect match
    tokens_a = [10, 20, 30]
    tokens_b = [10, 20, 30]

    result = token_match_rate(tokens_a, tokens_b)

    assert result == 1.0

def test_different_tokens():
    # Check the match rate when some tokens are different
    tokens_a = [10, 20, 30, 40]
    tokens_b = [10, 20, 35, 45]

    result = token_match_rate(tokens_a, tokens_b)

    assert result == 0.5    
def test_unequal_length_tokens():
    # Check that extra tokens count as differences
    tokens_a = [10, 20, 30, 40]
    tokens_b = [10, 20]

    result = token_match_rate(tokens_a, tokens_b)

    assert result == 0.5    
def test_empty_tokens():
    # Check that two empty outputs are treated as identical
    tokens_a = []
    tokens_b = []

    result = token_match_rate(tokens_a, tokens_b)

    assert result == 1.0    
def test_one_empty_list():
    # Check that an empty output cannot match a non-empty output
    tokens_a = [10, 20, 30]
    tokens_b = []

    result = token_match_rate(tokens_a, tokens_b)

    assert result == 0.0    