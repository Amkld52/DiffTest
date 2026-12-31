import numpy as np

from difftest.metrics.comparator import compare_outputs
from difftest.metrics.top_k_overlap import _validate_k


def _generate_one(runner, prompt, limit, label):
    records = runner.generate([prompt], max_new_tokens=limit)
    if not isinstance(records, list):
        raise ValueError(f"{label}: generate() must return a list of records")
    if len(records) != 1:
        raise ValueError(f"{label}: expected one generation record, got {len(records)}")
    record = records[0]
    returned_prompt = getattr(record, "prompt", None)
    if not isinstance(returned_prompt, str) or returned_prompt != prompt:
        raise ValueError(f"{label}: missing or mismatched prompt")
    if not isinstance(getattr(record, "text", None), str):
        raise ValueError(f"{label}: text must be a string")
    ids = getattr(record, "token_ids", None)
    if not isinstance(ids, list):
        raise ValueError(f"{label}: token_ids must be a list")
    if len(ids) > limit:
        raise ValueError(f"{label}: {len(ids)} tokens exceed max_new_tokens={limit}")
    for i, token in enumerate(ids):
        if type(token) is not int or token < 0:
            raise ValueError(f"{label}: token_ids[{i}] must be a non-negative Python int")
    return record


def _checked_logits(runner, prompt, token_ids, label, k):
    logits = runner.get_logits(prompt)
    if np.ma.isMaskedArray(logits):
        raise ValueError(f"{label}: masked logits are not supported")
    if not isinstance(logits, np.ndarray) or not np.issubdtype(logits.dtype, np.floating):
        raise ValueError(f"{label}: logits must be a real floating-point NumPy array")
    if logits.ndim != 1 or not logits.size:
        raise ValueError(f"{label}: logits must be non-empty and one-dimensional")
    if k > logits.size:
        raise ValueError(f"{label}: k={k} cannot exceed the vocabulary size ({logits.size})")
    if not np.all(np.isfinite(logits)):
        raise ValueError(f"{label}: logits must contain only finite numbers")
    for i, token in enumerate(token_ids):
        if token >= logits.size:
            raise ValueError(
                f"{label}: token_ids[{i}]={token} outside vocabulary of size {logits.size}"
            )
    return logits


def compare_runners(
    runner_a, runner_b, prompt: str, k: int = 5, *, max_new_tokens: int = 32
) -> dict:
    """Compare two loaded runners with the same generation limit, using A as reference."""
    if type(max_new_tokens) is not int or max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be a positive integer")
    _validate_k(k)

    label_a = f"Runner A ({runner_a.name})"
    label_b = f"Runner B ({runner_b.name})"
    output_a = _generate_one(runner_a, prompt, max_new_tokens, label_a)
    output_b = _generate_one(runner_b, prompt, max_new_tokens, label_b)

    logits_a = _checked_logits(runner_a, prompt, output_a.token_ids, label_a, k)
    logits_b = _checked_logits(runner_b, prompt, output_b.token_ids, label_b, k)
    if logits_a.size != logits_b.size:
        raise ValueError(
            f"{label_a} and {label_b} must have the same vocabulary size "
            f"(got {logits_a.size} and {logits_b.size})"
        )

    # Compare the results using our existing metrics
    metrics = compare_outputs(
        output_a.token_ids,
        output_b.token_ids,
        logits_a,
        logits_b,
        k=k,
    )

    return {
        "prompt": prompt,
        "runner_a": runner_a.name,
        "runner_b": runner_b.name,
        "output_a": output_a.text,
        "output_b": output_b.text,
        "metrics": metrics,
    }
