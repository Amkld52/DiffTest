import numpy as np
import pytest

from difftest.runners.base import BaseRunner, GenerationResult


class FakeRunner(BaseRunner):
    name = "fake"

    def load(self, model_id, **options):
        self.loaded = model_id

    def generate(self, prompts, max_new_tokens=32):
        return [GenerationResult(p, "x", [1]) for p in prompts]

    def get_logits(self, prompt):
        return np.zeros(4, dtype=np.float32)


def test_base_runner_cannot_be_used_directly():
    with pytest.raises(TypeError):
        BaseRunner()


def test_subclass_follows_interface():
    r = FakeRunner()
    r.load("some-model")
    out = r.generate(["hi"])
    assert out[0].prompt == "hi"
    assert out[0].token_ids == [1]
    assert r.get_logits("hi").shape == (4,)


def test_activations_default_is_not_supported():
    with pytest.raises(NotImplementedError):
        FakeRunner().get_activations("hi")
