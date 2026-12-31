"""Which precision does each tensor in a GGUF file really have?

A file named Q6_K or Q4_K_M can mix precisions (the converter keeps some
tensors at higher precision), so the name alone does not say what was run.
This lists, for every GGUF in GGUF_VARIANTS plus each model's Q8_0 file,
how many tensors use each type and the type of the output head and the
token embeddings. Needs the small `gguf` package (pip install gguf).
Writes docs/figures/gguf_tensor_types.json.

Usage: python scripts/gguf_tensor_types.py
"""
import json
from collections import Counter
from pathlib import Path

import benchmark as b
from gguf import GGUFReader

Q8_FILES = {"Qwen/Qwen2.5-0.5B-Instruct": "models/qwen2.5-0.5b-instruct-q8_0.gguf",
            "ibm-granite/granite-4.0-350m": "models/granite-4.0-350m-Q8_0.gguf",
            "EleutherAI/pythia-410m": "models/pythia-410m.Q8_0.gguf",
            "openai-community/gpt2-medium": "models/gpt2-medium.Q8_0.gguf"}
OUT = Path("docs/figures/gguf_tensor_types.json")


def describe(path):
    tensors = {t.name: t.tensor_type.name for t in GGUFReader(path).tensors}
    return {"file": path, "counts": dict(Counter(tensors.values())),
            "output.weight": tensors.get("output.weight", "(tied to token_embd)"),
            "token_embd.weight": tensors.get("token_embd.weight")}


def main():
    result = {}
    for model, q8 in Q8_FILES.items():
        files = {"q8_0": q8} | {k: v[0] for k, v in b.GGUF_VARIANTS[model].items()}
        result[model] = {name: describe(path) for name, path in files.items()}
        for name, d in result[model].items():
            print(f"{model:<36}{name:<8}{d['counts']}  head {d['output.weight']}  "
                  f"embeddings {d['token_embd.weight']}")
    OUT.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
