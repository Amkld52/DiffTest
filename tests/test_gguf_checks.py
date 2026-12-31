"""Tests for the GGUF-vs-HF name mappings (no models or files needed)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from check_gguf_weights import hf_norm_name
from qwen_16bit_gap import hf_name


def test_qwen_tensor_names_map_to_hf():
    assert hf_name("token_embd.weight") == "model.embed_tokens.weight"
    assert hf_name("output.weight") == "model.embed_tokens.weight"   # tied head
    assert hf_name("blk.3.attn_q.bias") == "model.layers.3.self_attn.q_proj.bias"
    assert hf_name("blk.0.ffn_down.weight") == "model.layers.0.mlp.down_proj.weight"
    assert hf_name("blk.0.attn_norm.weight") == "model.layers.0.input_layernorm.weight"
    assert hf_name("something.else") is None


def test_norm_names_per_architecture():
    assert hf_norm_name("qwen2", "blk.2.ffn_norm.weight") == \
        "model.layers.2.post_attention_layernorm.weight"
    assert hf_norm_name("gpt2", "blk.5.attn_norm.weight") == "h.5.ln_1.weight"
    assert hf_norm_name("gpt2", "output_norm.weight") == "ln_f.weight"
    assert hf_norm_name("gptneox", "blk.0.ffn_norm.weight") == \
        "gpt_neox.layers.0.post_attention_layernorm.weight"
    assert hf_norm_name("gptneox", "output_norm.weight") == "gpt_neox.final_layer_norm.weight"
    assert hf_norm_name("llama", "output_norm.weight") == "model.norm.weight"
