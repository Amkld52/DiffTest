def first_divergence(tokens_a: list[int], tokens_b: list[int]) -> int | None:
    """Find the first position where two token sequences differ."""

    for i, (a, b) in enumerate(zip(tokens_a, tokens_b)):
        if a != b:
            return i

    if len(tokens_a) != len(tokens_b):
        return min(len(tokens_a), len(tokens_b))

    return None