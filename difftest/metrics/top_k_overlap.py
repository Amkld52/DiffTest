import numpy as np


def _validate_k(k: int) -> None:
    """Check the constraints that do not depend on vocabulary size."""
    if not isinstance(k, int) or isinstance(k, bool):
        raise ValueError("k must be an integer")

    if k <= 0:
        raise ValueError("k must be greater than zero")


def top_k_overlap(logits_a: np.ndarray, logits_b: np.ndarray, k: int = 5) -> float:
    """Return the fraction of shared top-k IDs, breaking ties by lower token ID."""
    _validate_k(k)
    if np.ma.isMaskedArray(logits_a) or np.ma.isMaskedArray(logits_b):
        raise ValueError("Top-K overlap does not support masked logits")

    # Both logits arrays should be one-dimensional
    if logits_a.ndim != 1 or logits_b.ndim != 1:
        raise ValueError("Logits must be one-dimensional arrays")

    # Both models should have the same vocabulary size
    if logits_a.shape != logits_b.shape:
        raise ValueError("Logits must have the same vocabulary size")

    # Empty arrays cannot be compared
    if logits_a.size == 0:
        raise ValueError("Logits arrays cannot be empty")

    # Check that k does not exceed the vocabulary size
    if k > logits_a.size:
        raise ValueError("k cannot exceed the vocabulary size")

    # Reject NaN and infinity values
    if not np.all(np.isfinite(logits_a)) or not np.all(np.isfinite(logits_b)):
        raise ValueError("Logits must contain only finite numbers")

    # lexsort uses the last key first. Reversing the ascending order gives
    # descending logits and ascending IDs without negating the logits.
    negative_ids = -np.arange(logits_a.size)
    top_a = np.lexsort((negative_ids, logits_a))[::-1][:k]
    top_b = np.lexsort((negative_ids, logits_b))[::-1][:k]

    # Count how many top token IDs both models share
    common_tokens = np.intersect1d(top_a, top_b)

    # Return the proportion of shared tokens
    return len(common_tokens) / k
