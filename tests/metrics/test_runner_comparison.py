"""Exercise the real comparison pipeline without loading inference backends."""

from dataclasses import dataclass
from unittest.mock import Mock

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


@pytest.fixture
def runners():
    return (
        FakeRunner("reference", "yes", [1], [0, 1]),
        FakeRunner("candidate", "yes", [1], [0, 1]),
    )


def test_explicit_generation_limits_and_positional_k(runners):
    for runner in runners:
        runner.generate = Mock(wraps=runner.generate)
    for limit in (32, 1):
        options = {} if limit == 32 else {"max_new_tokens": limit}
        result = compare_runners(*runners, "Ready?", 1, **options)
        assert result["metrics"]["token_match_rate"] == 1.0
        for runner in runners:
            runner.generate.assert_called_with(["Ready?"], max_new_tokens=limit)


def test_limit_is_keyword_only(runners):
    with pytest.raises(TypeError):
        compare_runners(*runners, "Ready?", 1, 2)


@pytest.mark.parametrize("limit", [True, False, 0, -1, 1.5, "2", None])
def test_invalid_limit_rejected_before_generation(runners, limit):
    with pytest.raises(ValueError, match="max_new_tokens must be a positive integer"):
        compare_runners(*runners, "Ready?", 1, max_new_tokens=limit)
    assert all(not r.generation_calls and not r.logit_calls for r in runners)


@pytest.mark.parametrize(
    "records, message",
    [
        (None, "list of records"),
        ([], "one generation record, got 0"),
        ([None, None], "one generation record, got 2"),
        ([None], "missing or mismatched prompt"),
        ([GenerationResult(np.array(["Ready?"]), "yes", [1])], "mismatched prompt"),
        ([GenerationResult("Other", "yes", [1])], "mismatched prompt"),
        ([GenerationResult("Ready?", None, [1])], "text must be a string"),
        ([GenerationResult("Ready?", "yes", (1,))], "token_ids must be a list"),
        ([GenerationResult("Ready?", "yes", [1, 0])], "exceed max_new_tokens=1"),
    ],
)
def test_invalid_generation_record(runners, records, message):
    runners[1].generate = Mock(return_value=records)
    with pytest.raises(ValueError, match=rf"Runner B \(candidate\): .*{message}"):
        compare_runners(*runners, "Ready?", k=1, max_new_tokens=1)


@pytest.mark.parametrize("token", [-1, True, False, 1.0, "1", np.int64(1)])
def test_invalid_token_id(runners, token):
    runners[0].token_ids = [0, token]
    with pytest.raises(ValueError, match=r"Runner A \(reference\): token_ids\[1\].*non-negative"):
        compare_runners(*runners, "Ready?", k=1)


@pytest.mark.parametrize("side", [0, 1])
def test_token_id_checked_against_own_vocabulary(runners, side):
    runners[side].token_ids = [2]
    runners[1 - side].logits = np.ones(3)
    with pytest.raises(ValueError, match=rf"{runners[side].name}.*outside vocabulary of size 2"):
        compare_runners(*runners, "Ready?", k=1)


@pytest.mark.parametrize(
    "logits",
    [[0.0, 1.0], np.array([0, 1]), np.ones(2, complex), np.ones(2, bool), np.ones(2, object)],
)
def test_reject_non_float_runner_logits(runners, logits):
    runners[1].get_logits = Mock(return_value=logits)
    with pytest.raises(ValueError, match=r"Runner B \(candidate\).*real floating-point NumPy"):
        compare_runners(*runners, "Ready?", k=1)


def test_reject_empty_logits_even_for_empty_generation(runners):
    runners[0].token_ids = []
    runners[0].logits = np.array([])
    with pytest.raises(ValueError, match=r"Runner A \(reference\).*non-empty"):
        compare_runners(*runners, "Ready?", k=1)


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_accept_real_float_logits(runners, dtype):
    runners[0].logits = runners[0].logits.astype(dtype)
    result = compare_runners(*runners, "Ready?", k=1)
    assert result["metrics"]["kl_divergence"] == 0.0


@pytest.mark.parametrize("side", [0, 1])
def test_masked_logits_identify_runner(runners, side):
    runners[side].logits = np.ma.array([1.0, 2.0], mask=[False, True])
    with pytest.raises(ValueError, match=rf"{runners[side].name}.*masked"):
        compare_runners(*runners, "Ready?", k=1)


@pytest.mark.parametrize("k", [0, -1, True, False, 1.5, "2", None, np.int64(1)])
def test_invalid_k_skips_inference(runners, k):
    with pytest.raises(ValueError, match="k must"):
        compare_runners(*runners, "Ready?", k=k)
    assert all(not r.generation_calls and not r.logit_calls for r in runners)


def test_oversized_k_stops_at_first_vocabulary(runners):
    with pytest.raises(ValueError, match="reference.*cannot exceed the vocabulary size"):
        compare_runners(*runners, "Ready?", k=3)
    assert runners[0].logit_calls == ["Ready?"]
    assert not runners[1].logit_calls


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_custom_k_at_vocabulary_size(runners, dtype):
    runners[0].logits = np.array([1, 0], dtype=dtype)
    runners[1].logits = np.array([0, 1], dtype=dtype)
    assert compare_runners(*runners, "Ready?", k=2)["metrics"]["top_k_overlap"] == 1.0
