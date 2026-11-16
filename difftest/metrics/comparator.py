import numpy as np

from difftest.metrics.token_match import token_match_rate
from difftest.metrics.first_divergence import first_divergence
from difftest.metrics.top_k_overlap import top_k_overlap
from difftest.metrics.kl_divergence import kl_divergence


def compare_outputs(
    tokens_a: list[int],
    tokens_b: list[int],
    logits_a: np.ndarray,
    logits_b: np.ndarray,
    k: int = 5,
) -> dict:
    """Compare two model outputs using all four metrics."""

    return {
        "token_match_rate": token_match_rate(tokens_a, tokens_b),
        "first_divergence": first_divergence(tokens_a, tokens_b),
        "top_k_overlap": top_k_overlap(logits_a, logits_b, k),
        "kl_divergence": kl_divergence(logits_a, logits_b),
    }