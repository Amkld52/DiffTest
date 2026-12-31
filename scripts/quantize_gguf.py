"""Quantize a F16/BF16 GGUF with llama.cpp's own quantizer (via llama-cpp-python).

Uses the default recipe of each type, the same as the `llama-quantize` tool
of the llama.cpp version bundled with the installed llama-cpp-python, with no
importance matrix. Used to make quantized files from a GGUF converted here
from the HF weights, so they can be compared with the published ones.

Usage: python scripts/quantize_gguf.py IN.gguf OUT.gguf q8_0|q6_k|q5_k_m|q4_k_m
"""
import argparse
import os
import sys
from pathlib import Path

import llama_cpp

TYPES = {"q8_0": llama_cpp.LLAMA_FTYPE_MOSTLY_Q8_0, "q6_k": llama_cpp.LLAMA_FTYPE_MOSTLY_Q6_K,
         "q5_k_m": llama_cpp.LLAMA_FTYPE_MOSTLY_Q5_K_M, "q4_k_m": llama_cpp.LLAMA_FTYPE_MOSTLY_Q4_K_M}


def quantize(src, dst, kind):
    params = llama_cpp.llama_model_quantize_default_params()
    params.ftype = TYPES[kind]
    params.nthread = os.cpu_count() or 1
    status = llama_cpp.llama_model_quantize(str(src).encode(), str(dst).encode(), params)
    if status != 0 or not Path(dst).exists():
        sys.exit(f"quantizing {src} to {kind} failed (status {status})")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("src")
    parser.add_argument("dst")
    parser.add_argument("kind", choices=sorted(TYPES))
    args = parser.parse_args()
    quantize(args.src, args.dst, args.kind)
    print(f"saved {args.dst}")


if __name__ == "__main__":
    main()
