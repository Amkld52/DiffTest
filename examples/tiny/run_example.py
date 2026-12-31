"""End-to-end DiffTest example on a tiny test model (CPU, a few minutes).

Uses `trl-internal-testing/tiny-Qwen2ForCausalLM-2.5`: Qwen2.5's design and
tokenizer, random weights, about 5 MB. Its answers are nonsense; that does
not matter, because DiffTest compares engines, not answer quality.

Steps (each one is a `difftest` command, printed before it runs):
  1. compare    HF fp32 (reference) vs ONNX Runtime fp32 on the 21 prompts
  2. bench      speed of both setups (one run each)
  3. recommend  with strict limits (only exact matches pass) and loose ones
Then the scores are checked against expected/correctness.json.

Usage: python examples/tiny/run_example.py [work_folder]
(default work folder: ./difftest-example; results go to <work>/results/)
"""
import json
import math
import subprocess
import sys
from pathlib import Path

MODEL = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
SETUPS = "hf fp32 cpu,onnxruntime fp32 cpu"
EXPECTED = Path(__file__).resolve().parent / "expected"


def difftest(*args, work):
    """Run one `difftest` command in the work folder and return its output."""
    cmd = [sys.executable, "-m", "difftest.cli", *args]
    print("\n$ difftest " + " ".join(f'"{a}"' if " " in a else a for a in args), flush=True)
    proc = subprocess.run(cmd, cwd=work, capture_output=True, text=True, check=False)
    print(proc.stdout)
    if proc.returncode != 0:
        print(proc.stderr[-2000:])
        sys.exit(f"command failed with exit code {proc.returncode}")
    return proc.stdout


def check(work):
    """Compare the new scores with expected/correctness.json. Top-1 and
    token match must be equal; KL within 1e-6 (different CPUs round a little
    differently)."""
    new = json.loads((work / "results" / MODEL.replace("/", "--") / "correctness.json")
                     .read_text(encoding="utf-8"))
    old = json.loads((EXPECTED / "correctness.json").read_text(encoding="utf-8"))
    problems = []
    for a, b in zip(new["results"], old["results"]):
        if a["config"] != b["config"]:
            problems.append(f"setup {a['config']} != expected {b['config']}")
            continue
        for key in ["top1", "token_match"]:
            if a[key] != b[key]:
                problems.append(f"{a['config']} {key}: {a[key]} != expected {b[key]}")
        for key in ["mean_kl", "max_kl"]:
            if not math.isclose(a[key], b[key], abs_tol=1e-6):
                problems.append(f"{a['config']} {key}: {a[key]} != expected {b[key]}")
    if len(new["results"]) != len(old["results"]):
        problems.append("different number of setups than expected")
    return problems


def main():
    work = Path(sys.argv[1] if len(sys.argv) > 1 else "difftest-example").resolve()
    work.mkdir(parents=True, exist_ok=True)
    model = ["--model", MODEL]
    difftest("compare", *model, "--setups", SETUPS, work=work)
    difftest("bench", *model, "--setups", SETUPS, "--runs", "1", work=work)
    strict = difftest("recommend", *model, "--max-mean-kl", "0", "--min-top1", "1", work=work)
    loose = difftest("recommend", *model, "--max-mean-kl", "0.001", "--min-top1", "0.9",
                     work=work)
    problems = check(work)
    # Strict limits (KL exactly 0): the reference always passes. ONNX agrees
    # with it to rounding, so on some CPUs its KL is exactly 0 too; then it
    # passes as well and, being faster, is recommended. Both are correct.
    onnx_kl = next(r["mean_kl"] for r in json.loads(
        (work / "results" / MODEL.replace("/", "--") / "correctness.json")
        .read_text(encoding="utf-8"))["results"] if r["config"] == "onnxruntime fp32 cpu")
    allowed = ["hf fp32 cpu"] + (["onnxruntime fp32 cpu"] if onnx_kl == 0 else [])
    if not any(f"Recommended: {c}" in strict for c in allowed):
        problems.append(f"strict limits should recommend {' or '.join(allowed)}")
    # Loose limits: both setups pass; which one is faster depends on the machine.
    if loose.count("tok/s") < 2:
        problems.append("loose limits should let both setups pass")
    if problems:
        print("Example output differs from expected:")
        for p in problems:
            print("  " + p)
        sys.exit(1)
    print(f"Example finished; scores match {EXPECTED / 'correctness.json'}.")


if __name__ == "__main__":
    main()
