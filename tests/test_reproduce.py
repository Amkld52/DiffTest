"""Tests for scripts/reproduce.py: the number comparison, and fast mode end to end."""
import importlib.util
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from reproduce import compare_numbers


def test_equal_values_give_no_problems():
    data = {"a": 1.0, "b": [1, 2, {"c": "x"}], "d": True}
    assert compare_numbers(data, data) == []


def test_float_difference_beyond_tolerance_is_reported_with_its_path():
    problems = compare_numbers({"m": [{"kl": 0.0300}]}, {"m": [{"kl": 0.0298}]})
    assert problems == ["m[0].kl: 0.03, committed 0.0298"]


def test_tiny_float_difference_within_tolerance_passes():
    assert compare_numbers({"kl": 1.0 + 1e-12}, {"kl": 1.0}) == []
    assert compare_numbers({"kl": 5e-5}, {"kl": 0.0}, abs_tol=1e-4) == []


def test_missing_and_extra_keys_and_list_lengths_are_reported():
    problems = compare_numbers({"a": 1, "new": 2, "l": [1]}, {"a": 1, "old": 3, "l": [1, 2]})
    assert "new: not in the committed file" in problems
    assert "old: missing in the new results" in problems
    assert "l: 1 items, committed 2" in problems


def test_strings_and_booleans_must_match_exactly():
    assert compare_numbers({"s": "a"}, {"s": "b"}) == ["s: 'a', committed 'b'"]
    assert compare_numbers({"flag": True}, {"flag": False}) != []


needs_runners = pytest.mark.skipif(
    any(importlib.util.find_spec(m) is None
        for m in ["torch", "transformers", "llama_cpp", "onnxruntime"]),
    reason="needs torch, transformers, llama-cpp-python and onnxruntime")


@needs_runners
def test_fast_mode_matches_the_committed_numbers(monkeypatch):
    # Runs the tiny models (downloaded once, a few MB) and compares with
    # tests/data/reproduce_fast.json, as `reproduce.py --fast` does.
    import reproduce
    monkeypatch.chdir(Path(__file__).resolve().parent.parent)
    assert reproduce.fast(write_expected=False) == []
