"""Tests for scripts/compare_gguf_tensors.py on a tiny GGUF file written here."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

gguf = pytest.importorskip("gguf")
import compare_gguf_tensors as c


def write_gguf(path, tensors):
    """A GGUF file holding the given name -> (array, type) tensors."""
    from gguf.quants import quantize
    w = gguf.GGUFWriter(str(path), "test")
    for name, (array, qtype) in tensors.items():
        if qtype == gguf.GGMLQuantizationType.Q8_0:
            w.add_tensor(name, quantize(array, qtype), raw_dtype=qtype)
        else:
            w.add_tensor(name, array)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def test_same_weights_are_identical_and_changed_ones_are_found(tmp_path):
    rng = np.random.default_rng(0)
    ref = {"a.weight": rng.normal(size=(4, 64)).astype(np.float32),
           "b.weight": rng.normal(size=(4, 64)).astype(np.float32),
           "n.weight": rng.normal(size=64).astype(np.float32),
           "q.weight": rng.normal(size=(2, 64)).astype(np.float32)}
    changed = ref["b.weight"].copy()
    changed[0, 0] += 0.5
    F16, F32, Q8 = (gguf.GGMLQuantizationType.F16, gguf.GGMLQuantizationType.F32,
                    gguf.GGMLQuantizationType.Q8_0)
    path = tmp_path / "t.gguf"
    write_gguf(path, {"a.weight": (ref["a.weight"].astype(np.float16), F16),
                      "b.weight": (changed.astype(np.float16), F16),
                      "n.weight": (ref["n.weight"], F32),
                      "q.weight": (ref["q.weight"], Q8),
                      "extra.weight": (np.zeros(8, np.float32), F32)})
    result = c.compare_file(path, ref.get)
    rows = {r["tensor"]: r for r in result["tensors"]}
    assert rows["a.weight"]["identical"]            # same weights, rounded to F16
    assert not rows["b.weight"]["identical"]        # one value changed
    assert rows["b.weight"]["max_abs_diff"] == pytest.approx(0.5, abs=1e-2)
    assert rows["n.weight"]["identical"] and rows["n.weight"]["rel_l2"] == 0
    assert rows["q.weight"]["q8_blocks_identical"] == 1.0   # same weights, same quantizer
    assert "identical" not in rows["q.weight"]             # quantized: no exact check
    assert result["unmatched"] == ["extra.weight"]
    assert (result["identical"], result["differing"]) == (2, 1)


def test_qwen2_names():
    assert c.qwen2_hf_name("blk.7.ffn_up.weight") == "model.layers.7.mlp.up_proj.weight"
    assert c.qwen2_hf_name("output.weight") == "model.embed_tokens.weight"
    assert c.qwen2_hf_name("rope_freqs") is None
