"""Save a run for every configuration, so analyses never need the models again.

For each configuration in benchmark.py (or just --only), load the runner,
run the 21 category prompts, and save everything with difftest.collect:
    results/<model>/runs/<config>/run.json, p001.json, p001_logits.npy, ...
The exact model version is recorded: the Hub commit for Hugging Face and
ONNX, the file's SHA-256 for a GGUF file.

Usage: python scripts/collect_runs.py
       python scripts/collect_runs.py --only "llama.cpp q8 cpu"
"""
import argparse
import gc

import benchmark as b
import torch
from category_prompts import PROMPTS

from difftest.collect import collect, file_sha256, hub_commit, prompts_from

N_NEW = 16


def run_dir(label):
    """results/<model>/runs/<config>, with spaces made safe for file names."""
    return b.results_dir() / "runs" / label.replace(" ", "-")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", help="comma-separated configurations to collect")
    b.add_model_args(parser)
    args = parser.parse_args()
    b.use_model(args.model, args.gguf)

    labels = [c.strip() for c in args.only.split(",")] if args.only else list(b.CONFIGS)
    prompts = prompts_from(PROMPTS)
    for label in labels:
        stack, options = b.CONFIGS[label]
        if options.get("device") == "cuda" and not torch.cuda.is_available():
            print(f"skip {label}: no CUDA GPU")
            continue
        print(f"collecting {label} ...", flush=True)
        runner, model_id, options = b.make_runner(label)
        runner.load(model_id, **options)
        if stack == "llamacpp":
            version = "sha256:" + file_sha256(b.GGUF)
        elif stack == "onnx":
            version = runner.model_sha  # resolved by the runner when loading
        else:
            version = hub_commit(b.MODEL)
        # The GGUF file decides llama.cpp's precision; ONNX is always fp32.
        precision = options.get("precision") or ("q8_0" if stack == "llamacpp" else "fp32")
        run = collect(runner, prompts, run_dir(label), model=model_id,
                      precision=precision, device=options.get("device", "cpu"),
                      model_version=version, max_new_tokens=N_NEW)
        print(f"  saved {len(run.records)} prompts to {run_dir(label)}")
        del runner, run
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
