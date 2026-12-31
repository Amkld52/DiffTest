# Licence: a decision for the project owners

The repository has **no licence file**. Without one, the default copyright
rules apply: others may read the code on GitHub, but they have no permission
to copy, change or redistribute it. A licence is needed before anyone outside
the team can use DiffTest. This note lists the usual choices; choosing one is
for the team (the repository belongs to the project, not to one person), so
no `LICENSE` file has been added.

## Common choices

| licence | in one line | others must | good fit if |
|---|---|---|---|
| **MIT** | do anything, keep the notice | keep the copyright and licence text | you want the simplest, most widely accepted terms |
| **Apache-2.0** | like MIT, plus an explicit patent grant and a NOTICE file | keep notices, state significant changes | companies may use it; patent clarity matters |
| **BSD-3-Clause** | like MIT, plus "don't use our names to endorse" | keep the notice; no endorsement | you want MIT-like terms with that extra clause |
| **GPL-3.0** | copyleft: changed versions that are distributed must stay GPL | share source of distributed changes under GPL | you want improvements to stay open |
| **MPL-2.0** | file-level copyleft | share changes to the licensed files | a middle ground between MIT and GPL |

For a research tool meant to be reused and cited, MIT or Apache-2.0 are the
most common.

## Things to check before choosing

- **University rules:** some institutions own or have a say in student
  project code, or require a specific licence. Check with the supervisor.
- **Dependencies:** the libraries DiffTest uses are under permissive
  licences: torch (BSD-style), transformers (Apache-2.0), llama-cpp-python
  (MIT), onnxruntime (MIT), numpy (BSD). Check each version's own files
  before relying on this.
- **Models and data are separate:** the models DiffTest downloads keep their
  own licences (Apache-2.0 for Qwen2.5-0.5B, SmolLM2, Granite and Pythia; MIT
  for GPT-2). DiffTest's licence does not change them. The prompts in
  `scripts/*_prompts.py` were written for this project and would fall under
  the repository's licence.
- **Both authors agree:** with two contributors, both should agree to the
  licence.

## Once decided

1. Add `LICENSE` with the full licence text and the copyright line, for
   example `Copyright (c) 2026 <names>`.
2. Add `license = "<SPDX id>"` to `[project]` in `pyproject.toml`.
3. Mention it in the README.
