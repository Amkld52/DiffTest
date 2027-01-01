"""Tests for scripts/fill_docs.py: generated tables in the docs."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import fill_docs


@pytest.fixture
def fake_table(monkeypatch):
    monkeypatch.setitem(fill_docs.TABLES, "demo", lambda: "| a |\n|---|\n| 1 |\n")


def test_block_is_replaced_and_the_rest_kept(fake_table):
    text = "intro\n<!-- table: demo -->\nold numbers\n<!-- /table -->\noutro\n"
    new = fill_docs.fill(text)
    assert new == "intro\n<!-- table: demo -->\n| a |\n|---|\n| 1 |\n<!-- /table -->\noutro\n"
    assert fill_docs.fill(new) == new  # filling twice changes nothing


def test_unknown_table_name_is_an_error():
    with pytest.raises(KeyError, match="unknown table 'nope'"):
        fill_docs.fill("<!-- table: nope -->\nx\n<!-- /table -->")


def test_check_mode_reports_stale_docs(fake_table, tmp_path, monkeypatch):
    doc = tmp_path / "d.md"
    doc.write_text("<!-- table: demo -->\nstale\n<!-- /table -->\n")
    monkeypatch.setattr(fill_docs, "DOCS", [doc])
    monkeypatch.setattr("sys.argv", ["fill_docs.py", "--check"])
    with pytest.raises(SystemExit, match="out of date"):
        fill_docs.main()
    assert "stale" in doc.read_text()           # --check does not write
    monkeypatch.setattr("sys.argv", ["fill_docs.py"])
    fill_docs.main()
    assert "| 1 |" in doc.read_text()


def test_fmt():
    assert fill_docs.fmt(0.029783) == "0.0298"
    assert fill_docs.fmt(None) == "–"


def test_recommender_cell_shows_a_tie_instead_of_one_pick():
    tied = {"pick": "llama.cpp q8 cpu", "tied": ["llama.cpp q6_k cpu"]}
    assert fill_docs.pick_cell("Pythia-410M", tied) == "tie: llama.cpp Q8_0 / llama.cpp Q6_K"
    assert fill_docs.pick_cell("Pythia-410M", {"pick": "hf fp32 cpu", "tied": []}) == "HF fp32"
    assert fill_docs.pick_cell("Pythia-410M", {"pick": None, "tied": []}) == "none"


def test_analysis_name_labels_the_file_used():
    assert fill_docs.analysis_name("Qwen2.5-0.5B", "llama.cpp q8 selfconv cpu") == \
        "Qwen2.5-0.5B (self-converted)"
    assert "different weights" in fill_docs.analysis_name("Qwen2.5-0.5B", "llama.cpp q8 cpu")
    assert fill_docs.analysis_name("Pythia-410M", "llama.cpp q8 cpu") == "Pythia-410M"


def test_auc_cell_warns_when_few_prompts_changed():
    few = {"n_changed": 4, "a": 0.9, "a_ci": [0.8, 1.0]}
    many = {"n_changed": 27, "a": 0.9, "a_ci": [0.8, 1.0]}
    assert "4 changed prompts: interval likely too narrow" in fill_docs.auc_cell(few, "a")
    assert fill_docs.auc_cell(many, "a") == "0.9 [0.8, 1]"


def test_changed_prompt_counts_typed_in_results_md_match_analysis_json():
    # docs/results.md states the number of changed prompts in words next to
    # its AUC claims; they must agree with the result file.
    import json
    root = Path(__file__).resolve().parent.parent
    if not (root / "docs/figures/analysis.json").exists():
        pytest.skip("docs/ is not in this copy (the docker image leaves it out)")
    a = json.loads((root / "docs/figures/analysis.json").read_text(encoding="utf-8"))
    text = (root / "docs/results.md").read_text(encoding="utf-8")
    n = {m: v["n_changed"] for m, v in a["layers"].items()}
    official = a["qwen_official"]["Qwen2.5-0.5B"]["layers"]["n_changed"]
    assert (f"{n['Qwen2.5-0.5B']} for Qwen, {n['Granite-4.0-350M']} for\nGranite, "
            f"{n['SmolLM2-360M']} for SmolLM2, {n['Pythia-410M']} for Pythia, "
            f"{n['GPT-2-Medium']} for GPT-2") in text
    assert f"rests on only {n['Qwen2.5-0.5B']} changed\n  prompts" in text
    assert f"For Qwen ({n['Qwen2.5-0.5B']} changed prompts" in text
    assert f"(from only {n['Granite-4.0-350M']} changed prompts" in text
    assert f"GPT-2 ({n['GPT-2-Medium']} changed prompts)" in text
    assert f"claims for Qwen ({n['Qwen2.5-0.5B']} changed prompts),\n  Granite" in text
    assert (f"only {n['Qwen2.5-0.5B']} changed prompts ({official}\nwith the official file)"
            in text)
    assert fill_docs.FEW_EVENTS == 10 and "With\nfewer than 10" in text


def test_report_support_names_only_figures_and_tables_that_exist():
    # docs/report_support.md lists figures and generated tables for the
    # report; each must exist, and its typed numbers must match the files.
    import json
    import re
    root = Path(__file__).resolve().parent.parent
    doc = root / "docs/report_support.md"
    if not doc.exists():
        pytest.skip("docs/ is not in this copy (the docker image leaves it out)")
    text = doc.read_text(encoding="utf-8")
    for svg in re.findall(r"`([\w.-]+\.svg)`", text):
        assert (root / "docs/figures" / svg).exists(), svg
    for model in ["gpt2-medium", "granite-4.0-350m", "pythia-410m", "qwen2.5-0.5b", "smollm2-360m"]:
        assert (root / f"docs/figures/pareto-{model}-clean.svg").exists()
    section_c = text.split("## (c)")[1].split("## (d)")[0]
    # first column of the tables list: one or more `name`s, each a generated table
    for names in re.findall(r"^\| (`[a-z_0-9]+`(?:, `[a-z_0-9]+`)*) \|", section_c, re.MULTILINE):
        for name in re.findall(r"`([a-z_0-9]+)`", names):
            assert name in fill_docs.TABLES, name
    summary = json.loads((root / "docs/figures/results_summary.json").read_text(encoding="utf-8"))
    snap = json.loads((root / "docs/figures/results_snapshot.json").read_text(encoding="utf-8"))
    assert (summary[0]["prompts"], summary[0]["varied"]["prompts"]) == (129, 105)
    assert "129- and 105-prompt sets" in text
    assert snap["gpu_21"]["prompts"] == 21 and "Qwen on 21 prompts" in text
    assert fill_docs.FEW_EVENTS == 10 and "(fewer\n  than 10)" in text


def test_report_claims_rows_come_from_the_result_files():
    if not (fill_docs.FIGURES / "analysis.json").exists():
        pytest.skip("docs/ is not in this copy (the docker image leaves it out)")
    rows = fill_docs.report_claims().splitlines()[2:]
    assert len(rows) >= 15
    for row in rows:
        cells = [c.strip() for c in row.strip("|").split("|")]
        assert len(cells) == 6 and all(cells)
        path = fill_docs.Path(cells[4].strip("`"))
        assert path.exists() and fill_docs.Path(cells[5].strip("`")).exists()
    qwen = next(r for r in rows if "changed top token (Qwen)" in r)
    assert "interval likely too narrow" in qwen
