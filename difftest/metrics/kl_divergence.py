import numpy as np


# Absolute tolerance in nats, matching the saved-run correctness checks.
_KL_ROUNDING = 1e-9


def _checked_kl(value: float) -> float:
    if not np.isfinite(value):
        raise ValueError("Calculated KL divergence is non-finite")
    if value <= -_KL_ROUNDING:
        raise ValueError(f"Negative KL divergence exceeds rounding tolerance: {value}")
    return max(0.0, value)


def kl_divergence(logits_a: np.ndarray, logits_b: np.ndarray) -> float:
    """Calculate KL(A || B) in nats from next-token logits, with A as reference."""
    if np.ma.isMaskedArray(logits_a) or np.ma.isMaskedArray(logits_b):
        raise ValueError("KL divergence does not support masked logits")

    # Both inputs should contain scores for one prediction
    if logits_a.ndim != 1 or logits_b.ndim != 1:
        raise ValueError("Logits must be one-dimensional arrays")

    # Both models should have the same vocabulary size
    if logits_a.shape != logits_b.shape:
        raise ValueError("Logits must have the same vocabulary size")

    # We cannot compare empty distributions
    if logits_a.size == 0:
        raise ValueError("Logits arrays cannot be empty")

    # Check for NaN and infinity values
    if not np.all(np.isfinite(logits_a)) or not np.all(np.isfinite(logits_b)):
        raise ValueError("Logits must contain only finite numbers")

    # Tiny probabilities may underflow to zero. Overflow and invalid
    # operations indicate that the float64 calculation cannot be trusted.
    try:
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            # Convert to float64 for more accurate calculations
            logits_a = logits_a.astype(np.float64)
            logits_b = logits_b.astype(np.float64)

            # Shift logits to prevent numerical overflow
            shifted_a = logits_a - np.max(logits_a)
            shifted_b = logits_b - np.max(logits_b)

            # Calculate stable log probabilities using log-softmax
            log_probs_a = shifted_a - np.log(np.sum(np.exp(shifted_a)))
            log_probs_b = shifted_b - np.log(np.sum(np.exp(shifted_b)))

            # Convert reference log probabilities into probabilities
            probs_a = np.exp(log_probs_a)

            # Calculate KL(A || B)
            divergence = np.sum(probs_a * (log_probs_a - log_probs_b))
    except FloatingPointError as exc:
        raise ValueError("Non-finite intermediate in KL divergence calculation") from exc

    return _checked_kl(float(divergence))
