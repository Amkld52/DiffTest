"""Save a run for every configuration, so analyses never need the models again.

For each configuration in benchmark.py (or just --only), load the runner,
run the 21 category prompts, and save everything with difftest.collect:
    results/<model>/runs/<config>/run.json, p001.json, p001_logits.npy, ...
The exact model version is recorded: the Hub commit for Hugging Face and
ONNX, the file's SHA-256 for a GGUF file.

With --prompt-set extended it runs the 21 prompts plus the 108 in
extended_prompts.py (129 in all, the 21 keep ids p001-p021) and saves to
results/<model>/runs-extended/<config>/ instead, so the 21-prompt runs are
left untouched.

Usage: python scripts/collect_runs.py
       python scripts/collect_runs.py --only "llama.cpp q8 cpu"
       python scripts/collect_runs.py --prompt-set extended
"""
import argparse
import gc

import benchmark as b
from category_prompts import PROMPTS
from extended_prompts import EXTENDED
from varied_prompts import VARIED

from difftest.collect import collect, file_sha256, hub_commit, prompts_from
from difftest.integrity import MANIFEST, check_listed

N_NEW = 16
# Prompt sets: name -> [(category, text), ...]. The extended set starts with
# the 21 original prompts, so their ids (p001-p021) mean the same prompts.
# "varied" is a separate set of 105 prompts in five new categories (longer
# prompts, instructions, JSON, reasoning, translation).
PROMPT_SETS = {"category": PROMPTS, "extended": PROMPTS + EXTENDED, "varied": VARIED}


def suffix(prompt_set):
    """'' for the original 21 prompts, '-extended' etc. for other sets; used
    in folder and file names so each set keeps its own results."""
    return "" if prompt_set == "category" else f"-{prompt_set}"


def add_prompt_set_arg(parser):
    """--prompt-set, shared by collect_runs, correctness and pareto."""
    parser.add_argument("--prompt-set", default="category", choices=list(PROMPT_SETS),
                        help="category = the 21 prompts; extended = those plus 108 more; "
                             "varied = 105 prompts in five new categories")


def run_dir(label, prompt_set="category"):
    """results/<model>/runs<suffix>/<config>, with spaces made safe for file names."""
    return b.results_dir() / f"runs{suffix(prompt_set)}" / label.replace(" ", "-")


def main():
    # Imported here, not at the top: correctness.py, pareto.py and recommend.py
    # import this module for run_dir() and must work without torch installed.
    import torch

    parser = argparse.ArgumentParser()
    parser.add_argument("--only", help="comma-separated configurations to collect")
    b.add_model_args(parser)
    add_prompt_set_arg(parser)
    args = parser.parse_args()
    b.use_model(args.model, args.gguf)

    labels = [c.strip() for c in args.only.split(",")] if args.only else list(b.CONFIGS)
    prompts = prompts_from(PROMPT_SETS[args.prompt_set])
    out = {label: run_dir(label, args.prompt_set) for label in labels}
    for label in labels:
        stack, options = b.CONFIGS[label]
        if options.get("device") == "cuda" and not torch.cuda.is_available():
            print(f"skip {label}: no CUDA GPU")
            continue
        if not b.available(label):
            print(f"skip {label}: no GGUF file for this model")
            continue
        print(f"collecting {label} ...", flush=True)
        runner, model_id, options = b.make_runner(label)
        runner.load(model_id, **options)
        if stack == "llamacpp":
            digest = file_sha256(model_id)  # model_id is the GGUF path
            # A listed file that does not match the published hash (e.g. a
            # half-finished download) is refused: IntegrityError stops here.
            if not check_listed(model_id, digest):
                print(f"  warning: {model_id} is not in {MANIFEST}, so it cannot be "
                      "verified (add it with scripts/verify_models.py --fetch)")
            version = "sha256:" + digest
        elif stack == "onnx":
            version = runner.model_sha  # resolved by the runner when loading
        else:
            version = hub_commit(b.MODEL)
        # The GGUF file decides llama.cpp's precision; ONNX is always fp32.
        if stack == "llamacpp":
            precision = b.gguf_file(label)[1]
        else:
            precision = options.get("precision") or "fp32"
        run = collect(runner, prompts, out[label], model=model_id,
                      precision=precision, device=options.get("device", "cpu"),
                      model_version=version, max_new_tokens=N_NEW)
        print(f"  saved {len(run.records)} prompts to {out[label]}")
        del runner, run
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
