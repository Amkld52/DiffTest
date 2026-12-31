"""Tests for the GGUF provenance verdict, layer_summary --out and quantize_gguf."""
import csv
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import fill_docs
import layer_summary


def file_result(tensors):
    return {"file": "models/x.gguf", "tensors_compared": len(tensors), "tensors": tensors}


def test_same_weights_needs_exact_tensors_and_q8_blocks():
    good = [{"tensor": "n", "identical": True, "rel_l2": 0.0},
            {"tensor": "b", "identical": False, "rel_l2": 1e-9},          # float rounding only
            {"tensor": "q", "rel_l2": 0.004, "q8_blocks_identical": 0.5,
             "q8_blocks_identical_via_f16": 1.0},                         # quantized via F16
            {"tensor": "k", "rel_l2": 0.02}]                              # k-quant: size only
    assert fill_docs.provenance_row("M", file_result(good))[-1] == "same weights"
    norm_changed = [dict(good[0], identical=False, rel_l2=0.4)] + good[1:]
    assert fill_docs.provenance_row("M", file_result(norm_changed))[-1] == "DIFFERENT weights"
    blocks_changed = good[:2] + [dict(good[2], q8_blocks_identical_via_f16=0.9)] + good[3:]
    assert fill_docs.provenance_row("M", file_result(blocks_changed))[-1] == "DIFFERENT weights"


def test_official_qwen_rows_are_labelled_and_selfconverted_are_not():
    assert "different weights" in fill_docs.setup_name("Qwen2.5-0.5B", "llama.cpp q8 cpu")
    assert "different weights" not in fill_docs.setup_name("Qwen2.5-0.5B", "llama.cpp q8 selfconv cpu")
    assert "different weights" not in fill_docs.setup_name("Qwen2.5-0.5B", "hf bf16 cpu")
    assert "different weights" not in fill_docs.setup_name("SmolLM2-360M", "llama.cpp q8 cpu")
    assert fill_docs.mark_model("Pythia-410M") == "Pythia-410M"


def test_layer_summary_writes_labelled_json(tmp_path, monkeypatch):
    path = tmp_path / "layers.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["category", "prompt", "layer", "cosine", "rel_l2"])
        for layer, value in [(0, 0.5), (1, 0.1), (2, 0.3), (3, 9.0)]:  # 0 and last are skipped
            w.writerow(["english", "p", layer, 1.0, value])
    out = tmp_path / "drift.json"
    monkeypatch.setattr(sys, "argv", ["layer_summary.py", "--out", str(out), f"my run={path}"])
    layer_summary.main()
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["my run"]["all"] == pytest.approx(0.2)
    assert data["my run"]["peak_layer"] == 2 and data["my run"]["layers"] == 2


def test_quantize_writes_a_q8_file(tmp_path):
    pytest.importorskip("llama_cpp")
    import quantize_gguf
    from huggingface_hub import hf_hub_download
    # The tiny llama.cpp test model the other runner tests use (pinned commit).
    src = hf_hub_download("ggml-org/tiny-llamas", "stories260K.gguf",
                          revision="99dd1a73db5a37100bd4ae633f4cfce6560e1567")
    dst = tmp_path / "q8.gguf"
    quantize_gguf.quantize(src, dst, "q8_0")
    assert dst.exists() and dst.stat().st_size > 0


def test_analysis_config_uses_the_self_converted_qwen_files():
    import benchmark as b
    assert b.analysis_config("Qwen/Qwen2.5-0.5B-Instruct") == "llama.cpp q8 selfconv cpu"
    assert b.analysis_config("Qwen/Qwen2.5-0.5B-Instruct", "f16") == "llama.cpp f16 selfconv cpu"
    assert b.analysis_config("EleutherAI/pythia-410m") == "llama.cpp q8 cpu"
    # every label it can return is a real setup
    for model in ["Qwen/Qwen2.5-0.5B-Instruct", "EleutherAI/pythia-410m"]:
        for kind in ["q8", "f16"]:
            assert b.analysis_config(model, kind) in b.CONFIGS
