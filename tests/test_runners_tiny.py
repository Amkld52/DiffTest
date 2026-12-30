"""Check every runner end to end on tiny models (a few MB, random or toy weights).

The answers these models give are nonsense, and that is fine: these tests check
that the runners follow the interface and behave consistently, not that the
model is clever. The models are downloaded once into the Hugging Face cache
(not into this repo). Pinned revisions mean the files never change under us.
"""
import json
import os

import numpy as np
import pytest

# The light CI job does not install torch/transformers/llama.cpp/onnxruntime,
# so this file is skipped there. The "runners" CI job sets
# DIFFTEST_REQUIRE_RUNNERS=1: then a missing library is an error, not a silent
# skip, so that job can never pass without actually running these tests.
if os.environ.get("DIFFTEST_REQUIRE_RUNNERS") == "1":
    import llama_cpp  # noqa: F401
    import onnxruntime  # noqa: F401
    import torch
    import transformers  # noqa: F401
else:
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


def test_collected_run_matches_live_outputs(runner, tmp_path):
    # Saving a run and loading it back must give exactly what the runner
    # returns live, for every stack.
    from difftest.collect import collect, prompts_from
    pairs = [("test", p) for p in PROMPTS]
    run = collect(runner, prompts_from(pairs), tmp_path, model="tiny",
                  precision="fp32", max_new_tokens=N_NEW)
    live = runner.generate(PROMPTS, max_new_tokens=N_NEW)
    for rec, prompt, gen in zip(run.records, PROMPTS, live):
        assert rec.token_ids == gen.token_ids
        np.testing.assert_array_equal(rec.logits, runner.get_logits(prompt))
        acts = runner.get_activations(prompt)
        assert sorted(rec.activations) == sorted(acts)
        for i in acts:
            np.testing.assert_array_equal(rec.activations[i], acts[i])
    assert run.info["stack"] == runner.name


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


def test_onnx_generate_matches_hf(hf, ort):
    # Both runners do plain greedy decoding on the same weights, so they must
    # pick exactly the same tokens.
    for prompt in PROMPTS:
        expected = hf.generate([prompt], max_new_tokens=N_NEW)[0].token_ids
        assert ort.generate([prompt], max_new_tokens=N_NEW)[0].token_ids == expected


def test_generate_never_returns_a_stop_token(runner):
    # All runners stop at a stop token but leave it out of token_ids. Generate
    # many tokens so the toy models have a chance to emit one.
    for res in runner.generate(PROMPTS, max_new_tokens=64):
        assert all(not is_stop_token(runner, t) for t in res.token_ids)


def is_stop_token(runner, token_id):
    if isinstance(runner, LlamaCppRunner):
        import llama_cpp
        vocab = llama_cpp.llama_model_get_vocab(runner.llm.model)
        return llama_cpp.llama_vocab_is_eog(vocab, token_id)
    if isinstance(runner, HFRunner):
        eos = runner.model.generation_config.eos_token_id
        return token_id in (eos if isinstance(eos, list) else [eos])
    return token_id in runner.eos_ids


def test_onnx_records_the_exact_model_commit(ort):
    # The pinned revision is already a commit id, so it resolves to itself,
    # and the export folder says which commit the ONNX file was built from.
    assert ort.model_sha == HF_REVISION
    info = json.loads((ort.export_dir / "export_info.json").read_text())
    assert info["model_sha"] == HF_REVISION


def test_onnx_resolves_a_branch_name_to_a_commit():
    sha = OnnxRuntimeRunner._resolve_sha(HF_MODEL, "main")
    assert len(sha) == 40 and all(c in "0123456789abcdef" for c in sha)


def test_onnx_rejects_other_precisions():
    with pytest.raises(ValueError, match="only fp32"):
        OnnxRuntimeRunner().load(HF_MODEL, precision="fp16")


def test_llamacpp_gpu_layers_need_a_gpu_build(monkeypatch):
    # With a CPU-only build, asking for GPU layers must fail, not silently
    # run on the CPU under a "GPU" label.
    import llama_cpp
    monkeypatch.setattr(llama_cpp, "llama_supports_gpu_offload", lambda: False)
    with pytest.raises(RuntimeError, match="no GPU support"):
        LlamaCppRunner().load("unused.gguf", n_gpu_layers=-1)


# --- Awkward inputs (docs/runner_edge_cases.md) ----------------------------

def test_empty_prompt_is_refused_clearly(runner):
    # Before: HF and ONNX failed deep inside the model, and llama.cpp
    # returned a meaningless row of scores. Now all three say why.
    for call in (lambda: runner.generate([""], N_NEW), lambda: runner.get_logits(""),
                 lambda: runner.get_activations("")):
        with pytest.raises(ValueError, match="empty prompt"):
            call()


@pytest.mark.parametrize("prompt", [
    "h\u00e9llo \U0001F44B\U0001F3FD \u0645\u0631\u062d\u0628\u0627 \u4f60\u597d \u200b\u0301 \U0001F9EA",  # emoji, RTL, CJK, zero-width, combining
    "a   \n\n\n   b\t\t",                            # repeated spaces, newlines, tabs
    "a",                                             # a single token
])
def test_unusual_prompts_work_and_agree_with_logits(runner, prompt):
    gen = runner.generate([prompt], N_NEW)[0]
    logits = runner.get_logits(prompt)
    assert np.all(np.isfinite(logits))
    if gen.token_ids:
        assert gen.token_ids[0] == int(np.argmax(logits))
    assert len(runner.get_activations(prompt)) >= 2


def test_long_prompt(runner):
    prompt = "word " * 400  # about 400 tokens
    if runner.name == "llamacpp":
        # The tiny llama context is 128 tokens: a clear error, not a numpy one.
        with pytest.raises(ValueError, match="do not fit in the context size"):
            runner.get_logits(prompt)
        with pytest.raises(ValueError, match="do not fit in the context size"):
            runner.generate([prompt], N_NEW)
        # Activations use a context as long as the prompt, so they still work.
        assert len(runner.get_activations(prompt)) >= 2
    else:
        assert np.all(np.isfinite(runner.get_logits(prompt)))
        assert len(runner.generate([prompt], N_NEW)[0].token_ids) <= N_NEW


def test_stop_token_as_first_token_gives_empty_output(runner, monkeypatch):
    # Make the token the model would pick first count as a stop token: the
    # generation must then be empty (stop token not kept), without errors.
    prompt = PROMPTS[0]
    first = int(np.argmax(runner.get_logits(prompt)))
    if runner.name == "hf":
        monkeypatch.setattr(runner.model.generation_config, "eos_token_id", first)
    elif runner.name == "onnxruntime":
        monkeypatch.setattr(runner, "eos_ids", {first})
    else:
        import llama_cpp
        real = llama_cpp.llama_vocab_is_eog
        monkeypatch.setattr(llama_cpp, "llama_vocab_is_eog",
                            lambda vocab, tok: tok == first or real(vocab, tok))
    gen = runner.generate([prompt], N_NEW)[0]
    assert gen.token_ids == [] and gen.text == ""
