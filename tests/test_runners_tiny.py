"""Check every runner end to end on tiny models (a few MB, random or toy weights).

The answers these models give are nonsense, and that is fine: these tests check
that the runners follow the interface and behave consistently, not that the
model is clever. The models are downloaded once into the Hugging Face cache
(not into this repo). Pinned revisions mean the files never change under us.
"""
import numpy as np
import pytest

# CI does not install torch/transformers/llama.cpp/onnxruntime, so skip this file there.
torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("llama_cpp")
pytest.importorskip("onnxruntime")

from huggingface_hub import hf_hub_download

from difftest.runners.base import GenerationResult
from difftest.runners.hf import HFRunner
from difftest.runners.llamacpp import LlamaCppRunner
from difftest.runners.onnxrt import OnnxRuntimeRunner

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


@pytest.fixture(scope="module")
def ort(tmp_path_factory):
    # Export the tiny HF model to ONNX in a temporary folder (takes a few seconds).
    r = OnnxRuntimeRunner()
    r.load(HF_MODEL, revision=HF_REVISION,
           export_dir=tmp_path_factory.mktemp("onnx") / "tiny")
    return r


# Each test below runs once per runner: HF, llama.cpp and ONNX Runtime.
@pytest.fixture(params=["hf", "lc", "ort"])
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
    if isinstance(runner, LlamaCppRunner):
        return runner.llm.n_vocab()
    # ONNX: the graph's "logits" output has shape [batch, vocab].
    return runner.session.get_outputs()[0].shape[-1]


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


def test_llamacpp_activations_cover_every_layer(lc):
    import llama_cpp
    n_layer = llama_cpp.llama_model_n_layer(lc.llm.model)
    n_embd = llama_cpp.llama_model_n_embd(lc.llm.model)
    acts = lc.get_activations(PROMPTS[0])
    # Same numbering as HF: embedding output + one entry per transformer layer.
    assert sorted(acts) == list(range(n_layer + 1))
    for vec in acts.values():
        assert vec.shape == (n_embd,)
        assert vec.dtype == np.float32
        assert np.all(np.isfinite(vec))


def test_llamacpp_activations_are_repeatable_and_selectable(lc):
    full = lc.get_activations(PROMPTS[1])
    some = lc.get_activations(PROMPTS[1], layers=[0, 2])
    assert sorted(some) == [0, 2]
    np.testing.assert_array_equal(some[2], full[2])  # same input, same numbers
    # Making the extra context must not disturb normal use of the runner.
    assert len(lc.generate([PROMPTS[1]], max_new_tokens=2)) == 1


def test_onnx_logits_and_activations_match_hf(hf, ort):
    # Same weights, same fp32 maths, different engine: the numbers should agree
    # to within tiny rounding differences.
    for prompt in PROMPTS:
        np.testing.assert_allclose(ort.get_logits(prompt), hf.get_logits(prompt),
                                   atol=1e-4)
        a, b = ort.get_activations(prompt), hf.get_activations(prompt)
        assert sorted(a) == sorted(b)
        for i in a:
            np.testing.assert_allclose(a[i], b[i], atol=1e-4)


def test_onnx_generate_matches_plain_greedy_hf(hf, ort):
    # Compare with HF greedy decoding with no extra settings. HFRunner.generate
    # is not used here because it also applies the model's repetition_penalty.
    for prompt in PROMPTS:
        ids = hf.tokenizer(prompt, return_tensors="pt")
        with torch.no_grad():
            out = hf.model.generate(**ids, max_new_tokens=N_NEW, do_sample=False,
                                    repetition_penalty=1.0)
        expected = out[0][ids["input_ids"].shape[1]:].tolist()
        assert ort.generate([prompt], max_new_tokens=N_NEW)[0].token_ids == expected


def test_onnx_rejects_other_precisions():
    with pytest.raises(ValueError, match="only fp32"):
        OnnxRuntimeRunner().load(HF_MODEL, precision="fp16")
