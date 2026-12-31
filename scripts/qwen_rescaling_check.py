"""Is the official Qwen F16 GGUF an equivalent rescaling of the HF weights?

A scale can be moved between two neighbouring parts of a layer without
changing what the model computes: from a norm into the linear layers that
read it, from v_proj's outputs into o_proj's inputs, or from up_proj's
outputs into down_proj's inputs. Then each tensor differs, but these
products stay the same:
  - q, k, v, gate, up:  W * diag(norm)                  (norm folded in)
  - v -> o:  W_o[:, head] @ (W_v[kv head] * diag(attn_norm)), every head
  - up -> down:  ||W_down[:, i]|| * ||W_up[i, :] * diag(ffn_norm)||, every channel i
gate feeds the SiLU, so no scale can move past it; only the norm fold applies.

For every layer this script compares those products between the official
F16 GGUF and the HF weights (relative L2: ||official - hf|| / ||hf||).
0 means the difference is only an equivalent rescaling; anything larger is
a real change of the weights. Writes docs/figures/qwen_rescaling.json.

Usage: python scripts/qwen_rescaling_check.py
"""
import json
from pathlib import Path

import numpy as np
from compare_gguf_tensors import as_float32, hf_reference

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
OFFICIAL = "models/qwen2.5-0.5b-instruct-fp16.gguf"
OUT = Path("docs/figures/qwen_rescaling.json")


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def products(get, layer, config):
    """The rescaling-invariant products of one layer (see the docstring)."""
    p = f"blk.{layer}."
    attn_norm, ffn_norm = get(p + "attn_norm.weight"), get(p + "ffn_norm.weight")
    out = {m: get(p + f"{m}.weight") * attn_norm for m in ["attn_q", "attn_k", "attn_v"]}
    out["ffn_gate"] = get(p + "ffn_gate.weight") * ffn_norm
    heads, kv_heads = config["heads"], config["kv_heads"]
    hd = out["attn_q"].shape[0] // heads
    wo, wv = get(p + "attn_output.weight"), out["attn_v"]
    group = heads // kv_heads
    out["v_to_o"] = np.concatenate(
        [wo[:, h * hd:(h + 1) * hd] @ wv[(h // group) * hd:(h // group + 1) * hd]
         for h in range(heads)], axis=1)
    wu = get(p + "ffn_up.weight") * ffn_norm
    out["up_to_down"] = np.linalg.norm(get(p + "ffn_down.weight"), axis=0) * np.linalg.norm(wu, axis=1)
    return out


def main():
    from gguf import GGUFReader
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(MODEL)
    config = {"heads": cfg.num_attention_heads, "kv_heads": cfg.num_key_value_heads}
    hf, _ = hf_reference(MODEL)
    tensors = {t.name: t for t in GGUFReader(OFFICIAL).tensors}

    def official(name):
        return as_float32(tensors[name])
    layers = []
    for layer in range(cfg.num_hidden_layers):
        a, b = products(official, layer, config), products(hf, layer, config)
        layers.append({"layer": layer, **{k: rel(a[k], b[k]) for k in a}})
    keys = [k for k in layers[0] if k != "layer"]
    summary = {k: {"min": min(r[k] for r in layers), "max": max(r[k] for r in layers),
                   "median": float(np.median([r[k] for r in layers]))} for k in keys}
    OUT.write_text(json.dumps({"model": MODEL, "official": OFFICIAL, "summary": summary,
                               "layers": layers}, indent=1), encoding="utf-8")
    for k, v in summary.items():
        print(f"{k:12s} rel L2 median {v['median']:.3g}  [{v['min']:.3g}, {v['max']:.3g}]")
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
