"""Regenerate the tables and figures behind docs/results.md and check them.

  python scripts/reproduce.py          full check, from the saved runs in results/
  python scripts/reproduce.py --fast   tiny test models only (a few MB, ~1 minute)
  python scripts/reproduce.py --write  full, and also overwrite docs/figures/
                                       and every generated table in the docs

Full mode
  1. Rebuild results_summary.json and the figures (results_figures.py),
     analysis.json and its figure (deep_analysis.py) and sample_size.json and
     its figure (sample_size.py), results_snapshot.json
     (snapshot_results.py), speed_runs5.json (summarise_speed.py),
     speed_clean.json (summarise_clean_speed.py), detectable.json
     (detectable.py) and recommender_eval_clean.json (recommend_eval.py on
     the clean speeds) in a temporary folder, from the saved
     runs. No model is loaded. Takes a few minutes.
  2. Compare every number with the committed copies in docs/figures/, and
     every figure file byte for byte. Numbers must agree to 1e-9 (relative);
     anything else is listed as a mismatch.
  3. Check that every generated table in the docs (fill_docs.py) matches the
     committed files. With --write, the tables are rewritten instead.
  Needs the saved runs (collect_runs.py --prompt-set extended, noise_stats.py
  and --prompt-set varied for every model); they are not in git.

Fast mode
  Runs the tiny Hugging Face test model (the one tests/test_runners_tiny.py
  uses, pinned to one commit) as HF fp32 (reference), a second HF fp32 run,
  HF bf16 and ONNX Runtime fp32 on four prompts, scores them with the same
  code as correctness.py, and compares with tests/data/reproduce_fast.json.
  The tiny llama.cpp model is run twice and must repeat exactly. Different
  CPUs can round bf16 differently, so KL is compared to 1e-4 (absolute) here.
  --write-expected rewrites the expected file.

Exit code 0 means everything matched; 1 means mismatches (listed).
"""
import argparse
import json
import math
import sys
import tempfile
from pathlib import Path

FIGURES = Path("docs/figures")
COMPARED_JSON = ["results_summary.json", "analysis.json", "sample_size.json",
                 "results_snapshot.json", "speed_runs5.json", "detectable.json",
                 "speed_clean.json", "recommender_eval_clean.json"]
COMPARED_FIGURES = ["kl-by-setup.svg", "q8-kl-by-category.svg", "q8-kl-varied-by-category.svg",
                    "layer-gap.svg", "margin-vs-change.svg", "sample-size.svg"]
FAST_EXPECTED = Path("tests/data/reproduce_fast.json")
TINY_HF = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
TINY_HF_REVISION = "edca82771e1fad8f0b7ce110ffe770c682043fec"
TINY_GGUF = ("ggml-org/tiny-llamas", "stories260K.gguf",
             "99dd1a73db5a37100bd4ae633f4cfce6560e1567")
FAST_PROMPTS = [("english", "Once upon a time"), ("numbers", "2 + 2 ="),
                ("code", "def add(a, b):"), ("english", "The sky is")]


def compare_numbers(new, old, path="", rel=1e-9, abs_tol=0.0):
    """Every difference between two JSON-like values, as readable strings.
    Floats must agree within `rel` (relative) or `abs_tol` (absolute); other
    values must be equal. Keys present on one side only are reported too."""
    problems = []
    if isinstance(old, dict) and isinstance(new, dict):
        for key in sorted(set(old) | set(new), key=str):
            where = f"{path}.{key}" if path else str(key)
            if key not in new:
                problems.append(f"{where}: missing in the new results")
            elif key not in old:
                problems.append(f"{where}: not in the committed file")
            else:
                problems += compare_numbers(new[key], old[key], where, rel, abs_tol)
    elif isinstance(old, list) and isinstance(new, list):
        if len(old) != len(new):
            problems.append(f"{path}: {len(new)} items, committed {len(old)}")
        for i, (a, b) in enumerate(zip(new, old)):
            problems += compare_numbers(a, b, f"{path}[{i}]", rel, abs_tol)
    elif isinstance(old, (int, float)) and isinstance(new, (int, float)) \
            and not isinstance(old, bool) and not isinstance(new, bool):
        if not math.isclose(new, old, rel_tol=rel, abs_tol=abs_tol):
            problems.append(f"{path}: {new!r}, committed {old!r}")
    elif new != old:
        problems.append(f"{path}: {new!r}, committed {old!r}")
    return problems


def full(write):
    """Rebuild everything from the saved runs and compare with docs/figures."""
    import deep_analysis
    import detectable
    import fill_docs
    import recommend_eval
    import results_figures
    import sample_size
    import snapshot_results
    import summarise_clean_speed
    import summarise_speed

    with tempfile.TemporaryDirectory() as tmp:
        out = FIGURES if write else Path(tmp)
        committed = {name: (FIGURES / name).read_bytes() for name in
                     COMPARED_JSON + COMPARED_FIGURES if (FIGURES / name).exists()}
        results_figures.main(out)
        deep_analysis.main(out)
        sample_size.main(out)
        snapshot_results.main(out)
        summarise_speed.main(out)
        summarise_clean_speed.main(out)
        detectable.main(out)
        rec = recommend_eval.evaluate("benchmark-clean.json")
        (out / "recommender_eval_clean.json").write_text(
            json.dumps(rec, indent=1, default=str), encoding="utf-8")
        problems = []
        for name in COMPARED_JSON:
            if name not in committed:
                problems.append(f"{name}: no committed copy to compare with")
                continue
            new = json.loads((out / name).read_text(encoding="utf-8"))
            problems += [f"{name}: {p}" for p in
                         compare_numbers(new, json.loads(committed[name]))]
        for name in COMPARED_FIGURES:
            if name in committed and (out / name).read_bytes() != committed[name]:
                problems.append(f"{name}: figure differs from the committed file")
    # The doc tables are generated from docs/figures/ (now updated, if --write).
    for doc in fill_docs.DOCS:
        text = doc.read_text(encoding="utf-8")
        new = fill_docs.fill(text)
        if new != text:
            if write:
                doc.write_text(new, encoding="utf-8")
                print(f"updated tables in {doc}")
            else:
                problems.append(f"{doc}: generated tables out of date (run with --write)")
    return problems


def fast_numbers():
    """Run the tiny models and return the numbers fast mode checks."""
    from correctness import compare
    from huggingface_hub import hf_hub_download

    from difftest.collect import collect, load_run, prompts_from
    from difftest.runners.hf import HFRunner
    from difftest.runners.llamacpp import LlamaCppRunner
    from difftest.runners.onnxrt import OnnxRuntimeRunner

    prompts = prompts_from(FAST_PROMPTS)
    numbers = {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)

        def run(name, runner, precision):
            collect(runner, prompts, tmp / name, model=TINY_HF, precision=precision,
                    model_version=TINY_HF_REVISION, max_new_tokens=8)
            return load_run(tmp / name)

        def hf(precision):
            r = HFRunner()
            r.load(TINY_HF, precision=precision, device="cpu", revision=TINY_HF_REVISION)
            return r

        ref = run("ref", hf("fp32"), "fp32")
        onnx = OnnxRuntimeRunner()
        onnx.load(TINY_HF, revision=TINY_HF_REVISION, export_dir=tmp / "onnx")
        for name, other in [("hf fp32 rerun", run("rerun", hf("fp32"), "fp32")),
                            ("hf bf16", run("bf16", hf("bf16"), "bf16")),
                            ("onnxruntime fp32", run("onnx", onnx, "fp32"))]:
            result = compare(ref, other)
            numbers[name] = {k: result[k] for k in ["mean_kl", "max_kl", "top1", "token_match"]}
        path = hf_hub_download(TINY_GGUF[0], TINY_GGUF[1], revision=TINY_GGUF[2])
        lc = LlamaCppRunner()
        lc.load(path, n_ctx=128)
        first, second = (run(f"lc{i}", lc, "q8_0") for i in (1, 2))
        numbers["llama.cpp rerun"] = {k: compare(first, second)[k]
                                      for k in ["mean_kl", "max_kl", "top1", "token_match"]}
    return numbers


def fast(write_expected):
    numbers = fast_numbers()
    if write_expected:
        FAST_EXPECTED.parent.mkdir(parents=True, exist_ok=True)
        FAST_EXPECTED.write_text(json.dumps(numbers, indent=1), encoding="utf-8")
        print(f"wrote {FAST_EXPECTED}")
        return []
    expected = json.loads(FAST_EXPECTED.read_text(encoding="utf-8"))
    return compare_numbers(numbers, expected, abs_tol=1e-4)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--fast", action="store_true", help="tiny test models only")
    parser.add_argument("--write", action="store_true",
                        help="full mode: also overwrite docs/figures/ with the new files")
    parser.add_argument("--write-expected", action="store_true",
                        help="fast mode: rewrite tests/data/reproduce_fast.json")
    args = parser.parse_args()
    problems = fast(args.write_expected) if args.fast else full(args.write)
    mode = "fast" if args.fast else "full"
    if problems:
        print(f"{mode} reproduction: {len(problems)} mismatch(es)")
        for p in problems[:50]:
            print("  " + p)
        sys.exit(1)
    print(f"{mode} reproduction: everything matches")


if __name__ == "__main__":
    main()
