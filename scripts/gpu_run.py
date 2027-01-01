"""Run the GPU setups for the five models on the 129 prompts (Colab or Kaggle).

PARTLY TESTED: everything except the GPU steps was tested without using a
GPU (arguments, downloads with the hash check, the zip, and a dry run of
the whole pipeline on CPU with a tiny model). The GPU setups themselves
have never run. docs/gpu_run.md lists exactly what was and was not tested.
On a fresh GPU session, scripts/gpu_colab.sh installs everything and then
runs this script.

For each model in MODELS, one process per step (memory is freed each time):
  0. download its Q8_0 GGUF at the commit in docs/figures/model_files.json
     and check its size and SHA-256 (a wrong file stops the run)
  1. collect_runs.py --prompt-set extended   for every setup in SETUPS
  2. correctness.py  --prompt-set extended --check-tokens
  3. benchmark.py --runs N                   speed on this GPU machine
  4. pareto.py --prompt-set extended and sample_compare.py
It then checks that the HF weights are the version the CPU runs used
(docs/figures/results_summary.json) and zips the small result files, in
the same format as the CPU runs, to results/gpu_summary.zip. Inside the zip
everything sits under gpu/, so unpacking it never overwrites CPU results.
The raw runs stay on the GPU machine.

A setup that fails (for example GPU llama.cpp without a CUDA build) is
reported and skipped; the others still run.

Qwen's Q8_0 here is the official file, which holds different weights from
the HF model (docs/gguf_provenance.md); the docs label its results.

Usage: python scripts/gpu_run.py [--runs 5] [--model-index 0] [--dry-run]
  --dry-run  no GPU needed: the same steps on CPU with a tiny test model,
             two CPU setups, the 21-prompt set and one speed run
"""
import argparse
import json
import platform
import subprocess
import sys
import zipfile
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
MANIFEST = ROOT / "docs/figures/model_files.json"
CPU_SUMMARY = ROOT / "docs/figures/results_summary.json"
# (HF model, its Q8_0 GGUF file; repo, commit and hash come from MANIFEST)
MODELS = [
    ("Qwen/Qwen2.5-0.5B-Instruct", "qwen2.5-0.5b-instruct-q8_0.gguf"),
    ("HuggingFaceTB/SmolLM2-360M-Instruct", "smollm2-360m-instruct-q8_0.gguf"),
    ("ibm-granite/granite-4.0-350m", "granite-4.0-350m-Q8_0.gguf"),
    ("EleutherAI/pythia-410m", "pythia-410m.Q8_0.gguf"),
    ("openai-community/gpt2-medium", "gpt2-medium.Q8_0.gguf"),
]
# The CPU reference is collected again here, so every setup in the results
# comes from the same machine and library versions.
SETUPS = ["hf fp32 cpu", "hf fp32 cuda", "hf fp16 cuda", "hf int8 cuda",
          "hf int4 cuda", "llama.cpp q8 cuda"]
# Dry run: the tiny model the runner tests use, two setups a CPU can run.
DRY_MODEL = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
DRY_SETUPS = ["hf fp32 cpu", "onnxruntime fp32 cpu"]
SUMMARIES = ["correctness-extended.json", "correctness.json", "benchmark.json",
             "pareto-extended.md", "pareto-extended.svg", "pareto.md", "pareto.svg",
             "sample_compare.md"]


def manifest_entry(file_name, manifest=MANIFEST):
    """The manifest entry (repo, revision, size, sha256) for one GGUF file."""
    entries = [e for e in json.loads(Path(manifest).read_text(encoding="utf-8"))
               if e["file"] == file_name]
    if len(entries) != 1:
        raise KeyError(f"{file_name}: {len(entries)} entries in {manifest}, expected 1")
    return entries[0]


def fetch_gguf(entry, models_dir="models"):
    """The GGUF at the manifest's commit, checked. A file already on disk is
    kept only if its size and SHA-256 match; otherwise it is downloaded again
    and checked again. A file that still does not match stops the run."""
    from difftest.integrity import IntegrityError, verify
    path = Path(models_dir) / entry["file"]
    try:
        verify(path, entry["sha256"], entry["size"])
        print(f"OK (already here) {path}")
        return path
    except IntegrityError as err:
        print(f"downloading {entry['repo']}/{entry['file']} @ {entry['revision'][:7]} ({err})")
    from huggingface_hub import hf_hub_download
    hf_hub_download(entry["repo"], entry["file"], revision=entry["revision"],
                    local_dir=str(models_dir), force_download=True)
    try:
        verify(path, entry["sha256"], entry["size"])
    except IntegrityError as err:
        sys.exit(f"refusing to run: {err}")
    print(f"OK (downloaded, size and SHA-256 match) {path}")
    return path


def preflight(dry_run):
    """Say up front what this machine can and cannot run; return its details."""
    import torch
    env = {"python": platform.python_version(), "torch": torch.__version__,
           "cuda_available": torch.cuda.is_available()}
    if dry_run:
        print("dry run: CPU only, tiny model")
        return env
    if not torch.cuda.is_available():
        sys.exit("no CUDA GPU found: this script is for a GPU machine "
                 "(use --dry-run to test it on a CPU)")
    env["gpu"] = torch.cuda.get_device_name(0)
    print(f"GPU: {env['gpu']}, torch {torch.__version__}")
    try:
        import bitsandbytes  # int8 / int4 need it
        env["bitsandbytes"] = bitsandbytes.__version__
    except ImportError:
        print("warning: bitsandbytes missing, hf int8/int4 will fail")
    import llama_cpp
    env["llama_cpp_python"] = llama_cpp.__version__
    env["llama_cpp_gpu_offload"] = bool(llama_cpp.llama_supports_gpu_offload())
    if not env["llama_cpp_gpu_offload"]:
        print("warning: llama-cpp-python has no CUDA support, "
              "llama.cpp q8 cuda will fail (see docs/gpu_run.md)")
    return env


def run(script, model_id, gguf, *extra):
    """Run one script for one model; return True if it succeeded."""
    cmd = [sys.executable, str(SCRIPTS / script), "--model", model_id, "--gguf", str(gguf),
           *extra]
    print(f"\n$ {' '.join(cmd[1:])}", flush=True)
    return subprocess.run(cmd, check=False).returncode == 0


def results_folder(model_id):
    """results/<model>/, named like benchmark.results_dir()."""
    return Path("results") / model_id.replace("/", "--")


def version_check(model_id, prompt_set, summary=CPU_SUMMARY):
    """Compare the HF commit the new reference run used with the CPU runs'."""
    import benchmark as b
    from collect_runs import run_dir

    from difftest.collect import load_run
    b.use_model(model_id, "")
    used = load_run(run_dir("hf fp32 cpu", prompt_set)).info["model_version"]
    cpu = None
    if Path(summary).exists():  # not in the docker image, which leaves out docs/
        cpu = {m["model"]: m["model_version"]
               for m in json.loads(Path(summary).read_text(encoding="utf-8"))}.get(model_id)
    if cpu is None:
        return f"{model_id}: HF commit {used[:7]} (no CPU run to compare with)"
    if used != cpu:
        return (f"{model_id}: HF commit {used[:7]} DIFFERS from the CPU runs' {cpu[:7]}: "
                "these results compare other HF weights")
    return f"{model_id}: HF commit {used[:7]}, the same as the CPU runs"


def zip_results(model_ids, out, extra_files=()):
    """The small result files of each model, under gpu/ in the zip."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w") as z:
        for model_id in model_ids:
            folder = results_folder(model_id)
            for name in SUMMARIES:
                if (folder / name).exists():
                    z.write(folder / name, f"gpu/{folder.name}/{name}")
        for f in extra_files:
            z.write(f, f"gpu/{Path(f).name}")
    return out


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runs", type=int, default=5, help="benchmark runs per setup")
    parser.add_argument("--model-index", type=int, default=None, choices=range(len(MODELS)),
                        help="only this entry of MODELS (0-4)")
    parser.add_argument("--dry-run", action="store_true",
                        help="test the pipeline on CPU with a tiny model (no GPU needed)")
    args = parser.parse_args(argv)
    if args.runs < 1:
        parser.error("--runs must be at least 1")
    return args


def plan(args):
    """[(HF model, GGUF file name or None, setups, prompt set, speed runs)]."""
    if args.dry_run:
        return [(DRY_MODEL, None, DRY_SETUPS, "category", 1)]
    models = MODELS if args.model_index is None else [MODELS[args.model_index]]
    return [(m, f, SETUPS, "extended", args.runs) for m, f in models]


def main(argv=None):
    args = parse_args(argv)
    env = preflight(args.dry_run)
    failed, checks, done_models = [], [], []
    for model_id, gguf_name, setups, prompt_set, runs in plan(args):
        gguf = fetch_gguf(manifest_entry(gguf_name)) if gguf_name else ""
        done = []
        for setup in setups:
            if run("collect_runs.py", model_id, gguf, "--prompt-set", prompt_set, "--only", setup):
                done.append(setup)
            else:
                failed.append(f"{model_id}: {setup}")
        if "hf fp32 cpu" not in done:
            failed.append(f"{model_id}: no reference run, analysis skipped")
            continue
        done_models.append(model_id)
        steps = [("correctness.py", "--prompt-set", prompt_set, "--check-tokens"),
                 ("benchmark.py", "--runs", str(runs), "--only", ",".join(done)),
                 ("pareto.py", "--prompt-set", prompt_set)]
        if prompt_set == "extended":
            steps.append(("sample_compare.py",))  # 21 vs 129 prompts
        for script, *extra in steps:
            if not run(script, model_id, gguf, *extra):
                failed.append(f"{model_id}: {script}")
        checks.append(version_check(model_id, prompt_set))

    env.update({"failed": failed, "version_checks": checks, "dry_run": args.dry_run})
    Path("results").mkdir(exist_ok=True)
    env_file = Path("results/gpu_env.json")
    env_file.write_text(json.dumps(env, indent=1), encoding="utf-8")
    freeze = Path("results/gpu_pip_freeze.txt")  # exact versions installed
    freeze.write_text(subprocess.run([sys.executable, "-m", "pip", "freeze"], check=False,
                                     capture_output=True, text=True).stdout, encoding="utf-8")
    out = zip_results(done_models, "results/gpu_summary.zip", [env_file, freeze])
    print(f"\nsaved {out}")
    print(*checks, sep="\n")
    if failed:
        print("failed:", *failed, sep="\n  ")
        sys.exit(1)
    print("every setup ran")


if __name__ == "__main__":
    main()
