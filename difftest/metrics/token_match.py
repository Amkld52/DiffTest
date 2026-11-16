def token_match_rate(tokens_a: list[int], tokens_b: list[int]) -> float:
    """Calculate how many token positions match between two outputs."""

    if not tokens_a and not tokens_b:
        return 1.0

    matches = sum(a == b for a, b in zip(tokens_a, tokens_b))

    total = max(len(tokens_a), len(tokens_b))
    return matches / total