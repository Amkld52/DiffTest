"""Run the GPU setups on the 129 prompts, for a machine with an NVIDIA GPU.

UNTESTED: written on a CPU-only machine. Meant for a free Colab or Kaggle
GPU; see docs/gpu_run.md for the setup steps before running it.

For each model below it runs, one process per step (memory freed each time):
  1. collect_runs.py --prompt-set extended   for every setup in SETUPS
  2. correctness.py  --prompt-set extended   KL, top-1, token match with CIs
  3. benchmark.py --runs 3                   speed on this GPU machine
  4. pareto.py and sample_compare.py         best trade-offs, 21 vs 129
Then the small summary files are zipped to results/gpu_summary.zip, to
download and commit by hand (the raw runs stay on the GPU machine).

A setup that fails (for example GPU llama.cpp without a CUDA build) is
reported and skipped; the others still run.

Usage: python scripts/gpu_run.py [--runs 3] [--model-index 0]
"""
import argparse
import subprocess
import sys
import zipfile
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
# (HF model, local GGUF path, GGUF repo, GGUF file)
MODELS = [
    ("Qwen/Qwen2.5-0.5B-Instruct", "models/qwen2.5-0.5b-instruct-q8_0.gguf",
     "Qwen/Qwen2.5-0.5B-Instruct-GGUF", "qwen2.5-0.5b-instruct-q8_0.gguf"),
    ("HuggingFaceTB/SmolLM2-360M-Instruct", "models/smollm2-360m-instruct-q8_0.gguf",
     "HuggingFaceTB/SmolLM2-360M-Instruct-GGUF", "smollm2-360m-instruct-q8_0.gguf"),
]
# The CPU reference is collected again here, so every setup in the results
# comes from the same machine and library versions.
SETUPS = ["hf fp32 cpu", "hf fp32 cuda", "hf fp16 cuda", "hf int8 cuda",
          "hf int4 cuda", "llama.cpp q8 cpu", "llama.cpp q8 cuda"]
SUMMARIES = ["correctness-extended.json", "benchmark.json", "pareto-extended.md",
             "pareto-extended.svg", "sample_compare.md"]


def preflight():
    """Say up front what this machine can and cannot run."""
    import torch
    if not torch.cuda.is_available():
        sys.exit("no CUDA GPU found: this script is for a GPU machine")
    print(f"GPU: {torch.cuda.get_device_name(0)}, torch {torch.__version__}")
    try:
        import bitsandbytes  # noqa: F401  (int8 / int4 need it)
    except ImportError:
        print("warning: bitsandbytes missing, hf int8/int4 will fail")
    import llama_cpp
    if not llama_cpp.llama_supports_gpu_offload():
        print("warning: llama-cpp-python has no CUDA support, "
              "llama.cpp q8 cuda will fail (see docs/gpu_run.md)")


def run(script, model, *extra):
    """Run one script for one model; return True if it succeeded."""
    cmd = [sys.executable, str(SCRIPTS / script), "--model", model[0],
           "--gguf", model[1], *extra]
    print(f"\n$ {' '.join(cmd[1:])}", flush=True)
    return subprocess.run(cmd, check=False).returncode == 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=3, help="benchmark runs per setup")
    parser.add_argument("--model-index", type=int, default=None,
                        help="only this entry of MODELS (0 or 1)")
    args = parser.parse_args()
    preflight()

    from huggingface_hub import hf_hub_download
    models = MODELS if args.model_index is None else [MODELS[args.model_index]]
    failed = []
    for model in models:
        if not Path(model[1]).exists():
            hf_hub_download(model[2], model[3], local_dir="models")
        done = []
        for setup in SETUPS:
            if run("collect_runs.py", model, "--prompt-set", "extended", "--only", setup):
                done.append(setup)
            else:
                failed.append(f"{model[0]}: {setup}")
        if "hf fp32 cpu" not in done:
            failed.append(f"{model[0]}: no reference run, analysis skipped")
            continue
        run("correctness.py", model, "--prompt-set", "extended")
        run("benchmark.py", model, "--runs", str(args.runs), "--only", ",".join(done))
        run("pareto.py", model, "--prompt-set", "extended")
        run("sample_compare.py", model)

    out = Path("results/gpu_summary.zip")
    with zipfile.ZipFile(out, "w") as z:
        for folder in Path("results").iterdir():
            for name in SUMMARIES:
                if (folder / name).exists():
                    z.write(folder / name)
    print(f"\nsaved {out}")
    if failed:
        print("failed:", *failed, sep="\n  ")
    else:
        print("every setup ran")


if __name__ == "__main__":
    main()
