"""The `difftest` command: a thin wrapper around the scripts in scripts/.

    difftest compare    save outputs for several setups, then score them
    difftest bench      speed and memory of several setups
    difftest recommend  fastest setup inside correctness limits you give
    difftest reproduce  regenerate and check the published numbers (repo only)

Each command runs the matching script(s) as a separate Python process, with
the same options, so the scripts behave exactly as when run by hand. Options
can also come from a TOML config file (--config); options typed on the command
line win. Run `difftest <command> --help` for every option.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

DEFAULT_SETUPS = "hf fp32 cpu,llama.cpp q8 cpu,onnxruntime fp32 cpu"
DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_GGUF = "models/qwen2.5-0.5b-instruct-q8_0.gguf"
PROMPT_SETS = ["category", "extended", "varied"]


class UsageError(Exception):
    """A problem the user can fix (missing file, missing GPU, bad option)."""


def scripts_dir() -> Path:
    """Where the scripts are: installed as the `difftest_scripts` package, or
    the scripts/ folder next to this package in a git checkout."""
    try:
        import difftest_scripts
        return Path(difftest_scripts.__file__).parent
    except ImportError:
        return Path(__file__).resolve().parent.parent / "scripts"


def load_config(path: str | None) -> dict:
    """Settings from a TOML file. Keys are option names with "_" or "-",
    e.g. model = "...", setups = "...", max_mean_kl = 0.05."""
    if path is None:
        return {}
    import tomllib
    try:
        with open(path, "rb") as f:
            data = tomllib.load(f)
    except FileNotFoundError:
        raise UsageError(f"config file not found: {path}") from None
    except tomllib.TOMLDecodeError as err:
        raise UsageError(f"config file {path} is not valid TOML: {err}") from None
    return {key.replace("-", "_"): value for key, value in data.items()}


def setup_list(text: str) -> list[str]:
    return [s.strip() for s in text.split(",") if s.strip()]


def check_setups(setups: list[str], gguf: str, model: str = DEFAULT_MODEL) -> None:
    """Fail early, with a clear message, on things that would fail later."""
    import importlib.util
    sys.path.insert(0, str(scripts_dir()))
    try:
        import benchmark
        from benchmark import CONFIGS
    finally:
        sys.path.pop(0)
    unknown = [s for s in setups if s not in CONFIGS]
    if unknown:
        raise UsageError(f"unknown setup(s): {', '.join(unknown)}. "
                         f"Known: {', '.join(CONFIGS)}")
    if any(CONFIGS[s][0] == "llamacpp" and "variant" not in CONFIGS[s][1] for s in setups) \
            and not Path(gguf).exists():
        raise UsageError(f"GGUF file not found: {gguf}. Download it first (README, "
                         "Quick start) or pass --gguf, or leave out the llama.cpp setups.")
    benchmark.use_model(model, gguf)
    missing = [s for s in setups if CONFIGS[s][1].get("variant") and not benchmark.available(s)]
    if missing:
        raise UsageError(f"no GGUF file for {', '.join(missing)} with {model}: see "
                         "GGUF_VARIANTS in scripts/benchmark.py")
    if any(CONFIGS[s][1].get("device") == "cuda" for s in setups):
        has_cuda = False
        if importlib.util.find_spec("torch") is not None:
            import torch
            has_cuda = torch.cuda.is_available()
        if not has_cuda:
            gpu = [s for s in setups if CONFIGS[s][1].get("device") == "cuda"]
            raise UsageError(f"no CUDA GPU here, so these setups cannot run: "
                             f"{', '.join(gpu)}. Leave them out or use a GPU machine "
                             "(docs/gpu_run.md).")


def run_script(name: str, *args: str) -> None:
    """Run scripts/<name> in a new process; stop with its exit code on failure."""
    cmd = [sys.executable, str(scripts_dir() / name), *args]
    print("$ " + " ".join(["python", name, *args]), flush=True)
    code = subprocess.run(cmd, check=False).returncode
    if code != 0:
        raise SystemExit(code)


def cmd_compare(a) -> None:
    setups = setup_list(a.setups)
    check_setups(setups, a.gguf, a.model)
    if a.reference not in setups:
        setups.insert(0, a.reference)  # everything is scored against it
    model = ["--model", a.model, "--gguf", a.gguf]
    for setup in setups:  # one process per setup: one model in memory at a time
        run_script("collect_runs.py", *model, "--prompt-set", a.prompt_set, "--only", setup)
    run_script("correctness.py", *model, "--prompt-set", a.prompt_set,
               "--reference", a.reference)


def cmd_bench(a) -> None:
    setups = setup_list(a.setups)
    check_setups(setups, a.gguf, a.model)
    run_script("benchmark.py", "--model", a.model, "--gguf", a.gguf,
               "--runs", str(a.runs), "--only", ",".join(setups))


def cmd_recommend(a) -> None:
    if a.max_mean_kl is None or a.min_top1 is None:
        raise UsageError("recommend needs --max-mean-kl and --min-top1 (or both in the "
                         "config file). DiffTest has no default limits on purpose.")
    args = ["--model", a.model, "--gguf", a.gguf, "--prompt-set", a.prompt_set,
            "--max-mean-kl", str(a.max_mean_kl), "--min-top1", str(a.min_top1)]
    if a.min_token_match is not None:
        args += ["--min-token-match", str(a.min_token_match)]
    run_script("recommend.py", *args)


def cmd_reproduce(a) -> None:
    run_script("reproduce.py", *(["--fast"] if a.fast else []),
               *(["--write"] if a.write else []))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="difftest",
        description="Run one language model through several inference setups and "
                    "measure how far their outputs differ.",
        epilog="Results are written to results/<model>/ in the current folder.")
    parser.add_argument("--config", help="TOML file with default option values "
                                         "(command-line options win)")
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    def model_options(p, setups=True):
        p.add_argument("--model", help=f"Hugging Face model id (default {DEFAULT_MODEL})")
        p.add_argument("--gguf", help="matching llama.cpp GGUF file, needed for the "
                                      f"llama.cpp setups (default {DEFAULT_GGUF})")
        if setups:
            p.add_argument("--setups", help="comma-separated setups, as named in "
                                            f"scripts/benchmark.py (default: {DEFAULT_SETUPS})")

    p = sub.add_parser("compare", help="save outputs for each setup, then score them "
                                       "against the reference",
                       description="Collects every setup's outputs (one process each) "
                                   "and prints mean KL, top-1 and token match with 95% "
                                   "confidence intervals against the reference.")
    model_options(p)
    p.add_argument("--prompt-set", choices=PROMPT_SETS,
                   help="category = 21 prompts, extended = 129, varied = 105 in five "
                        "new categories (default category)")
    p.add_argument("--reference", help="setup the others are compared with "
                                       "(default hf fp32 cpu)")
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("bench", help="speed and memory of each setup",
                       description="Load time, latency, tokens per second and peak memory, "
                                   "each setup in fresh processes.")
    model_options(p)
    p.add_argument("--runs", type=int, help="fresh processes per setup (default 3)")
    p.set_defaults(func=cmd_bench)

    p = sub.add_parser("recommend", help="fastest setup inside correctness limits",
                       description="Needs `difftest compare` and `difftest bench` to have "
                                   "run first for the same model.")
    model_options(p, setups=False)
    p.add_argument("--prompt-set", choices=PROMPT_SETS, help="which correctness results "
                                                             "to use (default category)")
    p.add_argument("--max-mean-kl", type=float, help="largest allowed mean KL (required)")
    p.add_argument("--min-top1", type=float, help="smallest allowed top-1 agreement, "
                                                  "0-1 (required)")
    p.add_argument("--min-token-match", type=float, help="optional: smallest allowed "
                                                         "token match, 0-1")
    p.set_defaults(func=cmd_recommend)

    p = sub.add_parser("reproduce", help="regenerate and check the published numbers",
                       description="Only works inside a git checkout of DiffTest (it "
                                   "compares with the committed docs/figures/).")
    p.add_argument("--fast", action="store_true", help="tiny test models only")
    p.add_argument("--write", action="store_true", help="overwrite docs/figures/")
    p.set_defaults(func=cmd_reproduce)
    return parser


DEFAULTS = {"model": DEFAULT_MODEL, "gguf": DEFAULT_GGUF, "setups": DEFAULT_SETUPS,
            "prompt_set": "category", "reference": "hf fp32 cpu", "runs": 3}


def resolve(args: argparse.Namespace, config: dict) -> argparse.Namespace:
    """Fill options not given on the command line: config file, then defaults."""
    for key, value in vars(args).items():
        if value is None:
            setattr(args, key, config.get(key, DEFAULTS.get(key)))
    if getattr(args, "prompt_set", None) not in (None, *PROMPT_SETS):
        raise UsageError(f"prompt_set must be one of {', '.join(PROMPT_SETS)}")
    return args


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args = resolve(args, load_config(args.config))
        args.func(args)
    except UsageError as err:
        parser.exit(2, f"difftest: error: {err}\n")


if __name__ == "__main__":
    main()
