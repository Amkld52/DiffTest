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
