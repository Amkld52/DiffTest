"""Exercise the real comparison pipeline without loading inference backends."""

from dataclasses import dataclass

import numpy as np
import pytest

from difftest.metrics.runner_comparison import compare_runners


# Mirror difftest/runners/base.py from PRs #1 and #3 on this metrics-only branch.
@dataclass
class GenerationResult:
    prompt: str
    text: str
    token_ids: list[int]


class FakeRunner:
    def __init__(self, name, text, token_ids, logits):
        self.name = name
        self.text = text
        self.token_ids = token_ids
        self.logits = np.asarray(logits, dtype=float)
        self.generation_calls = []
        self.logit_calls = []

    def load(self, model_id: str, **options) -> None:
        pass  # The fixture already supplies the outputs.

    def generate(
        self, prompts: list[str], max_new_tokens: int = 32
    ) -> list[GenerationResult]:
        self.generation_calls.append((prompts.copy(), max_new_tokens))
        return [GenerationResult(p, self.text, self.token_ids.copy()) for p in prompts]

    def get_logits(self, prompt: str) -> np.ndarray:
        self.logit_calls.append(prompt)
        return self.logits.copy()


@pytest.mark.parametrize(
    "tokens_a, tokens_b, match, first",
    [
        ([0, 1], [0, 1], 1.0, None),
        ([0, 1, 2], [0, 3, 2], 2 / 3, 1),
        ([0, 1], [0], 0.5, 1),
        ([], [], 1.0, None),
        ([], [0], 0.0, 0),
    ],
)
def test_runner_workflow(tokens_a, tokens_b, match, first):
    prompt = "  Hello 🌍\n"
    logits = [6, 5, 4, 3, 2, 1]
    text_a = " ".join(map(str, tokens_a))
    text_b = " ".join(map(str, tokens_b))
    a = FakeRunner("reference", text_a, tokens_a, logits)
    b = FakeRunner("candidate", text_b, tokens_b, logits)

    result = compare_runners(a, b, prompt)

    for runner in (a, b):
        assert runner.generation_calls == [([prompt], 32)]
        assert runner.logit_calls == [prompt]
    assert result == {
        "prompt": prompt,
        "runner_a": "reference",
        "runner_b": "candidate",
        "output_a": text_a,
        "output_b": text_b,
        "metrics": {
            "token_match_rate": match,
            "first_divergence": first,
            "top_k_overlap": 1.0,
            "kl_divergence": 0.0,
        },
    }


def test_same_generation_can_have_different_next_token_scores():
    a = FakeRunner("reference", "yes", [0], [6, 5, 4, 3, 2, 1])
    b = FakeRunner("candidate", "yes", [0], [6, 5, 4, 3, 1, 2])
    metrics = compare_runners(a, b, "Ready?")["metrics"]
    assert metrics["token_match_rate"] == 1.0
    assert metrics["first_divergence"] is None
    assert metrics["top_k_overlap"] == 4 / 5
    assert metrics["kl_divergence"] > 0


def test_runner_order_controls_kl_and_custom_k_reaches_comparator():
    a = FakeRunner("reference", "yes", [0], np.log([0.9, 0.1]))
    b = FakeRunner("candidate", "no", [1], np.log([0.4, 0.6]))

    forward = compare_runners(a, b, "Ready?", k=1)["metrics"]
    reverse = compare_runners(b, a, "Ready?", k=1)["metrics"]

    assert forward["top_k_overlap"] == reverse["top_k_overlap"] == 0.0
    expected_ab = 0.9 * np.log(9 / 4) + 0.1 * np.log(1 / 6)
    expected_ba = 0.4 * np.log(4 / 9) + 0.6 * np.log(6)
    assert forward["kl_divergence"] == pytest.approx(expected_ab)
    assert reverse["kl_divergence"] == pytest.approx(expected_ba)


@pytest.mark.parametrize(
    "bad_logits, message",
    [
        ([np.nan, 0], "finite numbers"),
        ([1, np.inf], "finite numbers"),
        ([[1, 0]], "one-dimensional"),
        ([1, 0, 0], "same vocabulary size"),
    ],
)
def test_runner_logit_errors_propagate(bad_logits, message):
    a = FakeRunner("reference", "yes", [0], [1, 0])
    b = FakeRunner("candidate", "yes", [0], bad_logits)
    with pytest.raises(ValueError, match=message):
        compare_runners(a, b, "Ready?", k=1)
