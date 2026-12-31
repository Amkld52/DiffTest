"""Tests for the GGUF variant setups in scripts/benchmark.py (no models loaded)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import benchmark as b


@pytest.fixture(autouse=True)
def restore_model():
    model, gguf = b.MODEL, b.GGUF
    yield
    b.use_model(model, gguf)


def test_q8_setup_uses_the_gguf_option():
    b.use_model("Qwen/Qwen2.5-0.5B-Instruct", "models/some-q8.gguf")
    assert b.gguf_file("llama.cpp q8 cpu") == ("models/some-q8.gguf", "q8_0")


def test_variant_setups_look_up_their_file_and_true_precision():
    b.use_model("ibm-granite/granite-4.0-350m", "x.gguf")
    # Granite publishes BF16, not F16: the precision says what the file holds.
    assert b.gguf_file("llama.cpp f16 cpu") == ("models/granite-4.0-350m-bf16.gguf", "bf16")
    assert b.gguf_file("llama.cpp q4_k_m cpu")[1] == "q4_k_m"


def test_model_without_variants_cannot_run_them():
    b.use_model("Qwen/Qwen2.5-1.5B-Instruct", "x.gguf")
    with pytest.raises(FileNotFoundError, match="no q6_k GGUF listed"):
        b.gguf_file("llama.cpp q6_k cpu")
    assert not b.available("llama.cpp q6_k cpu")
    assert b.available("hf fp32 cpu")  # non-llama.cpp setups need no file


def test_listed_but_missing_file_is_not_available(tmp_path, monkeypatch):
    monkeypatch.setitem(b.GGUF_VARIANTS, "m/x", {"q6_k": (str(tmp_path / "none.gguf"), "q6_k")})
    b.use_model("m/x", "x.gguf")
    assert not b.available("llama.cpp q6_k cpu")
    (tmp_path / "none.gguf").write_bytes(b"")
    assert b.available("llama.cpp q6_k cpu")


def test_runner_options_do_not_include_the_variant_key():
    pytest.importorskip("llama_cpp")  # make_runner imports the llama.cpp runner
    b.use_model("EleutherAI/pythia-410m", "x.gguf")
    _, path, options = b.make_runner("llama.cpp q5_k_m cpu")
    assert path == "models/pythia-410m.Q5_K_M.gguf" and "variant" not in options
