# Contributing to DiffTest

DiffTest is a two-person project:
- Engines, benchmarking, tests, CI and Docker: Person A.
- Metrics, thresholds, layer bisection, prompt minimisation, reports and the
  CLI design: Person B.

Changes to `difftest/runners/base.py` or `docs/interface.md` need both people
to agree, because both sides depend on them.

## Set up

Python 3.12 or newer:

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
pip install -e . --no-deps
```

llama-cpp-python is compiled during the install, which needs a C/C++
compiler. Set `CMAKE_ARGS="-DGGML_NATIVE=OFF"` if the build will be copied to
another machine.

## Run the checks CI runs

CI (`.github/workflows/ci.yml`) has three jobs. Each one can be run locally.

| CI job | what it checks | locally |
|---|---|---|
| `test` | lint, and every test that needs no model libraries | `ruff check difftest scripts tests` then `pytest -q` in a venv with only `numpy pytest ruff` and `pip install -e . --no-deps` |
| `runners` | the three runners on tiny models, pinned versions | `DIFFTEST_REQUIRE_RUNNERS=1 pytest -q tests/test_runners_tiny.py` |
| `docker` | the image builds; light tests and the example run inside it | `docker build -t difftest . && docker run --rm difftest pytest -q --ignore=tests/test_runners_tiny.py && docker run --rm difftest python examples/tiny/run_example.py /tmp/example` |

In the full development venv, `ruff check difftest scripts tests && pytest -q`
runs everything, including the tiny-model tests, in about 1-2 minutes. Tests
that need torch, transformers, llama-cpp-python or onnxruntime are skipped
when those are missing. With `DIFFTEST_REQUIRE_RUNNERS=1` a missing library
is an error instead.

`python scripts/reproduce.py --fast` checks an installation end to end on
the tiny models. With the saved runs present, `python scripts/reproduce.py`
checks every published number.

## Conventions

- **One small change per commit**, with a message that says what changed
  and why. Add a section to `NOTES.md` for anything that changes results or
  methods.
- **Every number in `docs/` comes from a saved result file**, and the file
  is named. Re-run `python scripts/reproduce.py --write` after changing
  anything that affects results, and commit the updated `docs/figures/`.
- **State the limits** (models, machine, prompts) next to results. Do not
  claim more than the data shows.
- **Keep code simple and commented.** Both of us must be able to explain
  every line.
- **Never commit models or raw runs** (`models/`, `results/` are ignored),
  files over 5 MB, keys or tokens.
- **Heavy jobs one at a time** on an 8 GB machine: one model in memory
  (`collect_runs.py` and `benchmark.py` already use one process per setup).
