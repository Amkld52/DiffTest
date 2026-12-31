"""Compare every tensor of GGUF files with a reference, one by one.

The reference is either the Hugging Face safetensors of the model (only for
the Qwen2 layout, where llama.cpp's converter renames tensors but does not
reorder them) or another GGUF file with the same tensor names (for example
the HF weights converted by llama.cpp's own script at f32, which only
renames and reorders and does not round).

For each tensor of each file:
  - identical: equal to the reference after rounding the reference to the
    file's own storage type (F32, F16 or BF16). A file made from the same
    weights by a correct converter is identical on every tensor.
  - max_abs_diff and rel_l2 = ||file - ref|| / ||ref||, with the file's
    tensor dequantized to float32 first.
  - for Q8_0 tensors also q8_blocks_identical: share of 32-value blocks whose
    bytes equal the reference quantized to Q8_0 by gguf-py. Same weights and
    the same quantizer give 1.0. q8_blocks_identical_via_f16 does the same
    after first rounding the reference to F16, for files quantized from a F16
    file rather than from the original weights.

Needs the `gguf` package. Writes the JSON file given with --out.

Usage:
  python scripts/compare_gguf_tensors.py --reference hf:Qwen/Qwen2.5-0.5B-Instruct \\
      --gguf models/qwen2.5-0.5b-instruct-fp16.gguf --out docs/figures/x.json
  python scripts/compare_gguf_tensors.py --reference gguf:path/to/f32.gguf --gguf a.gguf b.gguf ...
"""
import argparse
import json
from pathlib import Path

import numpy as np

# GGUF block name -> HF module name in the Qwen2 layout.
QWEN2_NAMES = {"attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj",
               "attn_v": "self_attn.v_proj", "attn_output": "self_attn.o_proj",
               "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj",
               "attn_norm": "input_layernorm", "ffn_norm": "post_attention_layernorm"}


def qwen2_hf_name(gguf_name):
    """GGUF tensor name -> HF name (Qwen2 layout), or None if unknown."""
    if gguf_name == "token_embd.weight":
        return "model.embed_tokens.weight"
    if gguf_name == "output_norm.weight":
        return "model.norm.weight"
    if gguf_name == "output.weight":
        return "model.embed_tokens.weight"  # Qwen2.5-0.5B ties the head to the embeddings
    parts = gguf_name.split(".")  # blk.N.attn_q.weight
    if parts[0] == "blk" and parts[2] in QWEN2_NAMES:
        return f"model.layers.{parts[1]}.{QWEN2_NAMES[parts[2]]}.{parts[3]}"
    return None


def hf_reference(model):
    """name -> float32 array, from the HF safetensors in the local cache."""
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    folder = Path(snapshot_download(model, allow_patterns=["*.safetensors"]))
    # Which file holds which tensor; each tensor is read only when asked for,
    # so a larger model never has to fit in memory as float32 all at once.
    where = {}
    for file in sorted(folder.glob("*.safetensors")):
        with safe_open(file, framework="pt") as f:
            for k in f.keys():  # noqa: SIM118 (safe_open is not iterable)
                where[k] = file

    def lookup(gguf_name):
        name = qwen2_hf_name(gguf_name)
        if name not in where:
            return None
        with safe_open(where[name], framework="pt") as f:
            return f.get_tensor(name).float().numpy()
    return lookup, f"hf:{model}"


def gguf_reference(path):
    """name -> float32 array, from another GGUF file (dequantized if needed)."""
    from gguf import GGUFReader
    by_name = {t.name: t for t in GGUFReader(path).tensors}

    def lookup(gguf_name):
        t = by_name.get(gguf_name)
        if t is None and gguf_name == "output.weight":
            # A model with a tied head stores only token_embd; some files
            # store the head separately, which must then equal the embeddings.
            t = by_name.get("token_embd.weight")
        return None if t is None else as_float32(t)
    return lookup, f"gguf:{path}"


def as_float32(t):
    """A GGUF tensor as a float32 array in numpy (row-major) shape."""
    from gguf import GGMLQuantizationType as Q
    from gguf.quants import dequantize
    shape = tuple(int(n) for n in reversed(t.shape))  # GGUF lists dims fastest-first
    if t.tensor_type in (Q.F32, Q.F16):
        return np.asarray(t.data, dtype=np.float32).reshape(shape)
    return dequantize(t.data, t.tensor_type).astype(np.float32).reshape(shape)


def round_to(ref, tensor_type):
    """The reference rounded to the file's storage type, or None for a
    quantized type (compared by rel_l2 and, for Q8_0, by blocks)."""
    from gguf import GGMLQuantizationType as Q
    from gguf.quants import dequantize, quantize
    if tensor_type == Q.F32:
        return ref.astype(np.float32)
    if tensor_type == Q.F16:
        return ref.astype(np.float16).astype(np.float32)
    if tensor_type == Q.BF16:
        return dequantize(quantize(ref, Q.BF16), Q.BF16).astype(np.float32)
    return None


def compare_tensor(t, ref):
    """The numbers above for one tensor of a file against its reference."""
    from gguf import GGMLQuantizationType as Q
    from gguf.quants import quantize
    mine = as_float32(t)
    if mine.shape != ref.shape:
        return {"tensor": t.name, "type": t.tensor_type.name,
                "shape_mismatch": [list(mine.shape), list(ref.shape)]}
    diff = mine - ref
    norm = float(np.linalg.norm(ref))
    row = {"tensor": t.name, "type": t.tensor_type.name,
           "max_abs_diff": float(np.abs(diff).max()),
           "rel_l2": float(np.linalg.norm(diff) / norm) if norm else float(np.linalg.norm(diff))}
    rounded = round_to(ref, t.tensor_type)
    if rounded is not None:
        row["identical"] = bool(np.array_equal(mine, rounded))
    if t.tensor_type == Q.Q8_0:
        mine_bytes = np.asarray(t.data).reshape(-1, 34)  # 2-byte scale + 32 int8 per block
        ref_bytes = quantize(ref, Q.Q8_0).reshape(-1, 34)
        row["q8_blocks_identical"] = float(np.mean(np.all(mine_bytes == ref_bytes, axis=1)))
        via_f16 = quantize(ref.astype(np.float16).astype(np.float32), Q.Q8_0).reshape(-1, 34)
        row["q8_blocks_identical_via_f16"] = float(np.mean(np.all(mine_bytes == via_f16, axis=1)))
    return row


def compare_file(path, lookup):
    from gguf import GGUFReader
    rows, unmatched = [], []
    for t in GGUFReader(path).tensors:
        ref = lookup(t.name)
        if ref is None:
            unmatched.append(t.name)
            continue
        rows.append(compare_tensor(t, ref))
    exact = [r for r in rows if "identical" in r]
    rel = [r["rel_l2"] for r in rows if "rel_l2" in r]
    from difftest.integrity import sha256
    return {"file": str(path), "sha256": sha256(path), "tensors_compared": len(rows),
            "unmatched": unmatched,
            "shape_mismatches": sum("shape_mismatch" in r for r in rows),
            "exact_type_tensors": len(exact),
            "identical": sum(r["identical"] for r in exact),
            "differing": sum(not r["identical"] for r in exact),
            "rel_l2_max": max(rel) if rel else None,
            "rel_l2_median": float(np.median(rel)) if rel else None,
            "tensors": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--reference", required=True, help="hf:<model id> or gguf:<path>")
    parser.add_argument("--gguf", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    kind, _, where = args.reference.partition(":")
    lookup, label = hf_reference(where) if kind == "hf" else gguf_reference(where)
    out = {"reference": label, "files": []}
    for path in args.gguf:
        result = compare_file(path, lookup)
        out["files"].append(result)
        print(f"{path}: {result['tensors_compared']} compared, {result['identical']} identical, "
              f"{result['differing']} differ, rel_l2 max {result['rel_l2_max']:.3g}, "
              f"unmatched {len(result['unmatched'])}", flush=True)
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
