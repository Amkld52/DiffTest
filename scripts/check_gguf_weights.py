"""Do the GGUF files hold the same weights as the HF model they are compared with?

The norm weights (the scale vectors of every RMSNorm/LayerNorm) are stored
unrounded (F32) in every GGUF used here, so if a GGUF was made from the same
weights as the HF release, its norm tensors must equal HF's exactly. A
difference means the two engines run different weights, and a "llama.cpp vs
HF" comparison then mixes engine differences with weight differences.

Checks every norm tensor of every GGUF in GGUF_VARIANTS plus each model's
Q8_0 file. Needs the `gguf` package. Writes docs/figures/gguf_weight_check.json
and exits 1 if any file differs.

Usage: python scripts/check_gguf_weights.py
"""
import json
import sys
from pathlib import Path

import benchmark as b
import numpy as np

MODELS = {"Qwen/Qwen2.5-0.5B-Instruct": ("qwen2", "models/qwen2.5-0.5b-instruct-q8_0.gguf"),
          "HuggingFaceTB/SmolLM2-360M-Instruct": ("llama", "models/smollm2-360m-instruct-q8_0.gguf"),
          "ibm-granite/granite-4.0-350m": ("granite", "models/granite-4.0-350m-Q8_0.gguf"),
          "EleutherAI/pythia-410m": ("gptneox", "models/pythia-410m.Q8_0.gguf"),
          "openai-community/gpt2-medium": ("gpt2", "models/gpt2-medium.Q8_0.gguf")}
OUT = Path("docs/figures/gguf_weight_check.json")


def hf_norm_name(arch, gguf_name):
    """GGUF norm tensor name -> HF name, for the architectures used here."""
    if gguf_name == "output_norm.weight":
        return {"gpt2": "ln_f.weight",
                "gptneox": "gpt_neox.final_layer_norm.weight"}.get(arch, "model.norm.weight")
    _, layer, kind, _ = gguf_name.split(".")
    if arch == "gpt2":
        return f"h.{layer}." + {"attn_norm": "ln_1", "ffn_norm": "ln_2"}[kind] + ".weight"
    prefix = "gpt_neox.layers" if arch == "gptneox" else "model.layers"
    return f"{prefix}.{layer}." + {"attn_norm": "input_layernorm",
                                   "ffn_norm": "post_attention_layernorm"}[kind] + ".weight"


def hf_norms(model):
    """Every norm weight of the HF model, as float32 arrays."""
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    folder = Path(snapshot_download(model, allow_patterns=["*.safetensors"]))
    out = {}
    for file in folder.glob("*.safetensors"):
        with safe_open(file, framework="pt") as f:
            for k in f.keys():  # noqa: SIM118 (safe_open is not iterable)
                if "norm" in k or "ln_" in k or "layernorm" in k:
                    out[k.removeprefix("transformer.")] = f.get_tensor(k).float().numpy()
    return out


def check_file(arch, path, hf):
    from gguf import GGUFReader
    norms = [t for t in GGUFReader(path).tensors if t.name.endswith("norm.weight")]
    differ, unmatched = [], []
    for t in norms:
        name = hf_norm_name(arch, t.name)
        if name not in hf:
            unmatched.append(t.name)
        elif not np.array_equal(np.asarray(t.data, dtype=np.float32).ravel(), hf[name].ravel()):
            differ.append(t.name)
    return {"norm_tensors": len(norms), "differ": len(differ), "unmatched": unmatched,
            "first_differing": differ[:3]}


def main():
    result, bad = {}, []
    for model, (arch, q8) in MODELS.items():
        hf = hf_norms(model)
        files = [q8] + [p for p, _ in b.GGUF_VARIANTS.get(model, {}).values()]
        result[model] = {}
        for path in files:
            if not Path(path).exists():
                result[model][path] = {"missing": True}
                bad.append(path)
                continue
            r = check_file(arch, path, hf)
            result[model][path] = r
            print(f"{model:<36} {Path(path).name:<38} norm tensors {r['norm_tensors']:>3}  "
                  f"differ {r['differ']:>3}  unmatched {len(r['unmatched'])}")
            if r["differ"] or r["unmatched"]:
                bad.append(path)
    OUT.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"saved {OUT}")
    if bad:
        sys.exit(f"{len(bad)} file(s) do not hold the HF model's weights (or are missing)")


if __name__ == "__main__":
    main()
