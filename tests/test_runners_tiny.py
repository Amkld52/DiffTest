"""Check both runners end to end on tiny models (a few MB, random or toy weights).

The answers these models give are nonsense, and that is fine: these tests check
that the runners follow the interface and behave consistently, not that the
model is clever. The models are downloaded once into the Hugging Face cache
(not into this repo). Pinned revisions mean the files never change under us.
"""
import numpy as np
import pytest

# CI does not install torch/transformers/llama.cpp, so skip this file there.
torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("llama_cpp")

from huggingface_hub import hf_hub_download

from difftest.runners.base import GenerationResult
from difftest.runners.hf import HFRunner
from difftest.runners.llamacpp import LlamaCppRunner

# Same architecture and tokenizer as Qwen2.5, but about 5 MB with random weights.
HF_MODEL = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
HF_REVISION = "edca82771e1fad8f0b7ce110ffe770c682043fec"
# A 1 MB llama model that llama.cpp itself uses for testing.
GGUF_REPO = "ggml-org/tiny-llamas"
GGUF_FILE = "stories260K.gguf"
GGUF_REVISION = "99dd1a73db5a37100bd4ae633f4cfce6560e1567"

PROMPTS = ["Once upon a time", "2 + 2 ="]
N_NEW = 8


# "scope=module" loads each model once for the whole file, not once per test.
@pytest.fixture(scope="module")
def hf():
    r = HFRunner()
    # fp32 on CPU: works on every machine and gives the most stable numbers.
    r.load(HF_MODEL, precision="fp32", device="cpu", revision=HF_REVISION)
    return r


@pytest.fixture(scope="module")
def lc():
    path = hf_hub_download(GGUF_REPO, GGUF_FILE, revision=GGUF_REVISION)
    r = LlamaCppRunner()
    r.load(path, n_ctx=128)
    return r


# Each test below runs once with the HF runner and once with llama.cpp.
@pytest.fixture(params=["hf", "lc"])
def runner(request):
    return request.getfixturevalue(request.param)


def test_generate_returns_one_result_per_prompt(runner):
    out = runner.generate(PROMPTS, max_new_tokens=N_NEW)
    assert len(out) == len(PROMPTS)
    for prompt, res in zip(PROMPTS, out):
        assert isinstance(res, GenerationResult)
        assert res.prompt == prompt
        assert isinstance(res.text, str)
        assert all(isinstance(t, int) for t in res.token_ids)
        assert len(res.token_ids) <= N_NEW


def test_generate_is_deterministic(runner):
    # Greedy decoding: running twice must give exactly the same tokens.
    first = [r.token_ids for r in runner.generate(PROMPTS, max_new_tokens=N_NEW)]
    second = [r.token_ids for r in runner.generate(PROMPTS, max_new_tokens=N_NEW)]
    assert first == second


def vocab_size(runner):
    """How many tokens the loaded model knows, asked from the model itself."""
    if isinstance(runner, HFRunner):
        return runner.model.config.vocab_size
    return runner.llm.n_vocab()


def test_logits_are_a_finite_1d_float_array(runner):
    logits = runner.get_logits(PROMPTS[0])
    assert logits.ndim == 1
    assert logits.dtype == np.float32
    assert len(logits) == vocab_size(runner)  # one score per vocabulary entry
    assert np.all(np.isfinite(logits))


def test_first_generated_token_is_argmax_of_logits(runner):
    # get_logits and generate must agree: greedy decoding picks the
    # highest-scoring token, so the first new token is argmax(logits).
    for prompt in PROMPTS:
        tokens = runner.generate([prompt], max_new_tokens=1)[0].token_ids
        if tokens:  # empty only if the model stopped (end-of-text) straight away
            assert tokens[0] == int(np.argmax(runner.get_logits(prompt)))


def test_hf_activations_cover_every_layer(hf):
    acts = hf.get_activations(PROMPTS[0])
    # hidden_states = the embedding output + one entry per transformer layer.
    assert len(acts) == hf.model.config.num_hidden_layers + 1
    for vec in acts.values():
        assert vec.shape == (hf.model.config.hidden_size,)


def test_hf_activations_can_select_layers(hf):
    acts = hf.get_activations(PROMPTS[0], layers=[0, 1])
    assert sorted(acts) == [0, 1]


def test_llamacpp_activations_not_supported_yet(lc):
    with pytest.raises(NotImplementedError):
        lc.get_activations(PROMPTS[0])
