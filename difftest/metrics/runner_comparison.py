from difftest.metrics.comparator import compare_outputs


def compare_runners(runner_a, runner_b, prompt: str, k: int = 5) -> dict:
    """Compare two inference runners on the same prompt."""

    # Generate outputs using both runners
    output_a = runner_a.generate([prompt])[0]
    output_b = runner_b.generate([prompt])[0]

    # Get next-token prediction scores
    logits_a = runner_a.get_logits(prompt)
    logits_b = runner_b.get_logits(prompt)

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