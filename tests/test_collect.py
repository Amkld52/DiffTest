"""Tests for saving and loading runs (difftest/collect.py).

A fake runner with known outputs stands in for a real model, so these tests
need only numpy and run in the light CI job. tests/test_runners_tiny.py checks
the same thing with the real runners.
"""
import json

import numpy as np
import pytest

from difftest import collect as c
from difftest.runners.base import BaseRunner, GenerationResult

VOCAB, HIDDEN, LAYERS = 7, 4, 3


class FakeRunner(BaseRunner):
    """Outputs depend only on the prompt text, so they are easy to check."""

    name = "fake"

    def load(self, model_id, **options):
        pass

    def _seed(self, prompt):
        return sum(map(ord, prompt))

    def generate(self, prompts, max_new_tokens=32):
        return [GenerationResult(p, f"<{p}>", [self._seed(p) % VOCAB] * 2)
                for p in prompts]

    def get_logits(self, prompt):
        return np.random.default_rng(self._seed(prompt)).normal(size=VOCAB).astype(np.float32)

    def get_activations(self, prompt, layers=None):
        rng = np.random.default_rng(self._seed(prompt) + 1)
        acts = {i: rng.normal(size=HIDDEN).astype(np.float32) for i in range(LAYERS)}
        return acts if layers is None else {i: acts[i] for i in layers}


PAIRS = [("english", "hello"), ("code", "x = 1"), ("hindi", "नमस्ते")]


@pytest.fixture
def run(tmp_path):
    return c.collect(FakeRunner(), c.prompts_from(PAIRS), tmp_path / "run",
                     model="fake/model", precision="fp32", model_version="abc123")


def test_prompt_ids_are_numbered_in_order():
    ids = [p.prompt_id for p in c.prompts_from(PAIRS)]
    assert ids == ["p001", "p002", "p003"]


def test_saved_outputs_equal_what_the_runner_returned(run):
    fake = FakeRunner()
    for rec, (category, text) in zip(run.records, PAIRS):
        assert (rec.category, rec.prompt) == (category, text)
        assert rec.text == f"<{text}>"
        assert rec.token_ids == fake.generate([text])[0].token_ids
        np.testing.assert_array_equal(rec.logits, fake.get_logits(text))
        live = fake.get_activations(text)
        assert sorted(rec.activations) == sorted(live)
        for i in live:
            np.testing.assert_array_equal(rec.activations[i], live[i])


def test_records_use_the_interface_format(run, tmp_path):
    # Field names from the result record in docs/interface.md.
    record = json.loads((tmp_path / "run" / "p001.json").read_text(encoding="utf-8"))
    for field in ["prompt_id", "category", "stack", "model", "precision",
                  "text", "token_ids", "logits_path", "meta"]:
        assert field in record
    assert record["stack"] == "fake"
    # Paths are relative, so a run folder can be moved or shared whole.
    assert record["logits_path"] == "p001_logits.npy"


def test_run_info_records_what_produced_the_results(run):
    info = run.info
    assert info["model"] == "fake/model" and info["model_version"] == "abc123"
    assert info["precision"] == "fp32" and info["prompts"] == 3
    assert info["meta"]["max_new_tokens"] == 16
    assert "numpy" in info["meta"]["libraries"]
    assert info["meta"]["machine"]["python"]


def test_a_moved_run_folder_still_loads(run, tmp_path):
    moved = tmp_path / "elsewhere"
    (tmp_path / "run").rename(moved)
    again = c.load_run(moved)
    np.testing.assert_array_equal(again.records[0].logits, FakeRunner().get_logits("hello"))


def test_activations_can_be_skipped(tmp_path):
    run = c.collect(FakeRunner(), c.prompts_from(PAIRS), tmp_path, model="m",
                    precision="fp32", activations=False)
    assert all(r.activations == {} for r in run.records)
    assert not list(tmp_path.glob("*.npz"))


def test_custom_prompt_ids_keep_their_order(tmp_path):
    prompts = [c.Prompt("zeta", "a"), c.Prompt("alpha", "b")]
    run = c.collect(FakeRunner(), prompts, tmp_path, model="m", precision="fp32")
    assert [r.prompt_id for r in run.records] == ["zeta", "alpha"]
    assert run.by_id()["alpha"].prompt == "b"


def test_duplicate_prompt_ids_are_refused(tmp_path):
    with pytest.raises(ValueError, match="unique"):
        c.collect(FakeRunner(), [c.Prompt("p1", "a"), c.Prompt("p1", "b")],
                  tmp_path, model="m", precision="fp32")


def test_unfinished_run_is_refused(tmp_path):
    # run.json is written last, so its absence means the run did not finish.
    (tmp_path / "p001.json").write_text("{}")
    with pytest.raises(FileNotFoundError, match="unfinished"):
        c.load_run(tmp_path)


def test_missing_record_is_reported(run, tmp_path):
    (tmp_path / "run" / "p002.json").unlink()
    with pytest.raises(ValueError, match="p002.json is missing"):
        c.load_run(tmp_path / "run")


def test_unknown_format_version_is_refused(run, tmp_path):
    path = tmp_path / "run" / "run.json"
    info = json.loads(path.read_text())
    info["format_version"] = 999
    path.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="format version"):
        c.load_run(tmp_path / "run")


def test_file_sha256_matches_hashlib(tmp_path):
    import hashlib
    data = b"x" * 3_000_000  # more than one 1 MB block
    path = tmp_path / "model.bin"
    path.write_bytes(data)
    assert c.file_sha256(path) == hashlib.sha256(data).hexdigest()
