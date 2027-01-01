# Release checklist

For the first release (no release or tag exists yet). Tick each item in the
release pull request.

## Before

- [ ] **Licence chosen and `LICENSE` added** (`docs/licence_note.md`). Without
      it, others may not use the code.
- [ ] PR #2 (metrics) and the stacked pull requests from #5 on are merged
      into `main`, in order, with conflicts resolved (#1, #3 and #4 are
      already merged).
- [ ] `difftest.metrics` is listed in `[tool.setuptools] packages` in
      `pyproject.toml` (packages are listed by hand).
- [ ] The scripts use `difftest.metrics` where they now use
      `scripts/correctness.py`, if agreed.
- [ ] The version in `pyproject.toml` is set (currently `0.0.1`).
- [ ] `CHANGELOG.md`: "Unreleased" renamed to the version and date.

## Checks

- [ ] CI is green on `main`: `test`, `runners` and `docker`.
- [ ] Fresh install from the release commit in a new Python 3.12 venv
      (`pip install -r requirements.txt` then `pip install git+...@<commit>
      --no-deps`). `difftest --help` works, and `python
      examples/tiny/run_example.py` ends with "scores match".
- [ ] `python scripts/reproduce.py --fast` passes.
- [ ] With the saved runs: `python scripts/reproduce.py` reports "everything
      matches", or the differences are explained in NOTES.md.
- [ ] README quick start followed word for word in a fresh clone.
- [ ] The docs links resolve (every relative link in `README.md` and
      `docs/*.md`).
- [ ] No file over 5 MB, no models, raw runs, keys or tokens in git.

## Release

- [ ] Tag `vX.Y.Z` on `main` and push the tag.
- [ ] GitHub release with the changelog section and the known limitations
      from `docs/results.md`.
- [ ] Optional: build and publish the Docker image.

## After

- [ ] Open a new "Unreleased" section in `CHANGELOG.md`.
