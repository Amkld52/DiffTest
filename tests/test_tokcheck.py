"""Tests for difftest/tokcheck.py, with stand-in tokenizers (no models)."""
from difftest.tokcheck import Mismatch, compare


def split_words(text):
    return [hash(w) % 1000 for w in text.split(" ")]


def test_identical_tokenizers_report_nothing():
    assert compare(split_words, split_words, ["a b", "c d e", ""]) == []


def test_mismatches_are_listed_with_both_id_lists():
    def merge_newlines(text):   # like SmolLM2's GGUF: "\n\n" becomes one token
        return [1116 if t == "\n\n" else ord(t[0]) for t in text.replace("\n\n", " \n\n ").split(" ") if t]

    def keep_newlines(text):     # like HF here: two "\n" tokens
        return [198 if t == "\n" else ord(t[0]) for t in text.replace("\n", " \n ").split(" ") if t]

    found = compare(keep_newlines, merge_newlines, ["one two", "home.\n\n1."])
    assert [m.prompt for m in found] == ["home.\n\n1."]
    m = found[0]
    assert m.reference_ids != m.other_ids
    assert m.reference_ids[m.first_difference] == 198
    assert m.other_ids[m.first_difference] == 1116


def test_first_difference():
    assert Mismatch("p", [1, 2, 3], [1, 9, 3]).first_difference == 1
    assert Mismatch("p", [5], [6]).first_difference == 0            # Danube3-like
    assert Mismatch("p", [1, 2], [1, 2, 3]).first_difference == 2   # one is a prefix
